"""Hybrid retrieval + generation engine.

Vector search (Chroma) and BM25 keyword search, combined with reciprocal rank
fusion, then an LLM provider.
Falls back to an extractive answerer when no API key is configured so the
project is always demonstrable.
"""

import re
import time

import chromadb
from rank_bm25 import BM25Okapi

from app.ingest import get_embedding_function

RETRIEVAL_MODES = ("hybrid", "vector", "bm25")
RRF_K = 60  # constant from Cormack et al., 2009
CANDIDATES = 50


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    """Order ids by the sum of 1 / (k + rank) over every ranking they appear in."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class RAGEngine:
    def __init__(self, store_path="./chroma_db", llm_api_key=None,
                 llm_base_url=None, llm_model=None):
        self.client = chromadb.PersistentClient(path=store_path)
        self.embed_fn = get_embedding_function()
        self.collection = self.client.get_collection(
            "documents", embedding_function=self.embed_fn
        )
        self.api_key = llm_api_key
        self.base_url = llm_base_url
        self.model = llm_model or "gpt-4o-mini"
        self._bm25 = None
        self._bm25_ids: list[str] = []

    def close(self):
        try:
            self.client._system.stop()
        except Exception:  # noqa: BLE001
            pass

    def _bm25_index(self):
        """Build the keyword index, and rebuild it only when the store changes."""
        ids = self.collection.get(include=[])["ids"]
        if self._bm25 is None or ids != self._bm25_ids:
            data = self.collection.get(include=["documents"])
            self._bm25_ids = data["ids"]
            self._bm25 = BM25Okapi([tokenize(d) for d in data["documents"]])
        return self._bm25, self._bm25_ids

    def _vector_ranking(self, query: str, n: int) -> list[str]:
        n = min(n, self.collection.count())
        return self.collection.query(query_texts=[query], n_results=n, include=[])["ids"][0]

    def _bm25_ranking(self, query: str, n: int) -> list[str]:
        bm25, ids = self._bm25_index()
        scores = bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [ids[i] for i in ranked if scores[i] > 0]

    def _retrieve(self, query: str, k: int = 5, mode: str = "hybrid"):
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, not {mode!r}")
        start = time.perf_counter()
        if self.collection.count() == 0:
            return [], 0.0
        n = max(CANDIDATES, k)
        rankings = []
        if mode in ("hybrid", "vector"):
            rankings.append(self._vector_ranking(query, n))
        if mode in ("hybrid", "bm25"):
            rankings.append(self._bm25_ranking(query, n))
        ids = reciprocal_rank_fusion(rankings)[:k]
        top = []
        if ids:
            data = self.collection.get(ids=ids, include=["documents", "metadatas"])
            found = dict(zip(data["ids"], zip(data["documents"], data["metadatas"])))
            top = [
                {"text": found[i][0], "source": found[i][1].get("source", "unknown")}
                for i in ids
            ]
        elapsed_ms = (time.perf_counter() - start) * 1000
        return top, elapsed_ms

    def _ask_llm(self, query: str, context: str) -> str:
        if not self.api_key:
            return None
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key, base_url=self.base_url or None)
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer only using the provided context. If the "
                            "context lacks the answer, say 'Not covered in the "
                            "documents'. Be concise."
                        ),
                    },
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
                ],
            )
            return resp.choices[0].message.content
        except Exception:  # noqa: BLE001
            return None

    def _extractive_answer(self, query: str, docs: list[dict]) -> str:
        words = [w for w in query.lower().split() if len(w) > 3]
        best, best_score = None, 0
        for d in docs:
            score = sum(d["text"].lower().count(w) for w in words)
            if score > best_score:
                best, best_score = d["text"], score
        if not best:
            return "Not covered in the documents."
        return " ".join(best.split()[:80]) + " (… retrieved from source)"

    def answer(self, query: str, k: int = 5, collection: str = "documents"):
        docs, elapsed_ms = self._retrieve(query, k)
        context = "\n\n".join(d["text"][:1500] for d in docs)
        answer = self._ask_llm(query, context)
        provider = self.model if answer else "extractive-fallback"
        if answer is None:
            answer = self._extractive_answer(query, docs)
        return {
            "answer": answer,
            "sources": [
                {"text": d["text"][:300], "source": d["source"]} for d in docs
            ],
            "retrieval_time_ms": round(elapsed_ms, 2),
            "provider": provider,
        }

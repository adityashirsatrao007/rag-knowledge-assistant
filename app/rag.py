"""Hybrid retrieval + generation engine.

Vector search (Chroma) and BM25 keyword search, combined with reciprocal rank
fusion and optionally reranked, then an LLM provider.
Falls back to quoting the best sentence when no LLM is configured, so the project
is always demonstrable.
"""

import logging
import math
import re
import time
from collections import Counter

import chromadb
from rank_bm25 import BM25Okapi

from app.answers import (
    NOT_COVERED,
    SYSTEM_PROMPT,
    build_prompt,
    check_citations,
    has_words,
    is_refusal,
    split_sentences,
)
from app.ingest import get_embedding_function
from app.rerank import get_reranker

logger = logging.getLogger(__name__)

RETRIEVAL_MODES = ("hybrid", "vector", "bm25", "rerank")
RRF_K = 60  # constant from Cormack et al., 2009
CANDIDATES = 50
RERANK_CANDIDATES = 20
LLM_TIMEOUT_S = 60
# Without an LLM, decline when the best passage holds less than this share of the
# question's words, weighted by how rare they are.
MIN_COVERAGE = 0.5
QUESTION_WORDS = frozenset(
    "a an and are as at be by can could did do does for from had has have how i in is it its "
    "long many me much my of often on or our should that the their there they this to was we "
    "were what when where which who whom whose why will with would you your".split()
)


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
    def __init__(
        self, store_path="./chroma_db", llm_api_key=None, llm_base_url=None, llm_model=None
    ):
        self.client = chromadb.PersistentClient(path=store_path)
        self.embed_fn = get_embedding_function()
        self.collection = self.client.get_collection("documents", embedding_function=self.embed_fn)
        self.reranker = get_reranker()
        self.model = llm_model or "gpt-4o-mini"
        self.llm = None
        if llm_api_key or llm_base_url:
            from openai import OpenAI

            # Local servers such as Ollama need no key, but the client insists on one.
            self.llm = OpenAI(
                api_key=llm_api_key or "not-needed",
                base_url=llm_base_url or None,
                timeout=LLM_TIMEOUT_S,
            )
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._doc_freq: Counter[str] = Counter()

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
            tokens = [tokenize(d) for d in data["documents"]]
            self._bm25 = BM25Okapi(tokens)
            self._doc_freq = Counter(word for doc in tokens for word in set(doc))
        return self._bm25, self._bm25_ids

    def _vector_ranking(self, query: str, n: int) -> list[str]:
        n = min(n, self.collection.count())
        return self.collection.query(query_texts=[query], n_results=n, include=[])["ids"][0]

    def _bm25_ranking(self, query: str, n: int) -> list[str]:
        bm25, ids = self._bm25_index()
        scores = bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
        return [ids[i] for i in ranked if scores[i] > 0]

    def _rerank(self, query: str, ids: list[str]) -> list[str]:
        data = self.collection.get(ids=ids, include=["documents"])
        scores = dict(zip(data["ids"], self.reranker.score(query, data["documents"]), strict=True))
        return sorted(ids, key=scores.get, reverse=True)

    def _retrieve(self, query: str, k: int = 5, mode: str | None = None):
        """Return the best k passages and the time taken. Reranks if that is on."""
        mode = mode or ("rerank" if self.reranker else "hybrid")
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, not {mode!r}")
        if mode == "rerank" and not self.reranker:
            raise ValueError("mode 'rerank' needs RERANK=on")
        start = time.perf_counter()
        if self.collection.count() == 0:
            return [], 0.0
        n = max(CANDIDATES, k)
        rankings = []
        if mode != "bm25":
            rankings.append(self._vector_ranking(query, n))
        if mode != "vector":
            rankings.append(self._bm25_ranking(query, n))
        ids = reciprocal_rank_fusion(rankings)
        if mode == "rerank":
            ids = self._rerank(query, ids[:RERANK_CANDIDATES]) + ids[RERANK_CANDIDATES:]
        ids = ids[:k]
        top = []
        if ids:
            data = self.collection.get(ids=ids, include=["documents", "metadatas"])
            found = dict(
                zip(
                    data["ids"],
                    zip(data["documents"], data["metadatas"], strict=True),
                    strict=False,
                )
            )
            top = [
                {"text": found[i][0], "source": found[i][1].get("source", "unknown")} for i in ids
            ]
        elapsed_ms = (time.perf_counter() - start) * 1000
        return top, elapsed_ms

    def _ask_llm(self, query: str, docs: list[dict]) -> str | None:
        if not self.llm or not docs:
            return None
        try:
            resp = self.llm.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(query, docs)},
                ],
            )
            reply = resp.choices[0].message.content or ""
        except Exception as error:  # noqa: BLE001
            # The caller falls back to quoting, and says so in `provider`.
            logger.warning("LLM call failed, quoting instead: %s", type(error).__name__)
            return None
        return reply if has_words(reply) else None

    def _word_weights(self, query: str) -> dict[str, float]:
        """Weight the question's content words by rarity (BM25's smoothed idf)."""
        self._bm25_index()
        n = len(self._bm25_ids)
        words = set(tokenize(query)) - QUESTION_WORDS
        return {
            w: math.log(1 + (n - self._doc_freq[w] + 0.5) / (self._doc_freq[w] + 0.5))
            for w in words
        }

    def _extractive_answer(self, query: str, docs: list[dict]) -> str:
        """Quote the sentence that shares the most with the question, and cite it."""
        weights = self._word_weights(query)
        total = sum(weights.values())
        if not docs or not total:
            return NOT_COVERED

        def coverage(text: str) -> float:
            words = set(tokenize(text))
            return sum(v for w, v in weights.items() if w in words) / total

        scores = [coverage(d["text"]) for d in docs]
        best = scores.index(max(scores))
        sentences = split_sentences(docs[best]["text"])
        if scores[best] < MIN_COVERAGE or not sentences:
            return NOT_COVERED
        return f"{max(sentences, key=coverage)} [{best + 1}]"

    def answer(self, query: str, k: int = 5):
        docs, elapsed_ms = self._retrieve(query, k)
        answer = self._ask_llm(query, docs)
        provider = self.model if answer else "extractive-fallback"
        answer, cited = check_citations(answer or self._extractive_answer(query, docs), len(docs))
        if is_refusal(answer):
            answer, status, cited = NOT_COVERED, "not_covered", []
        else:
            status = "answered" if cited else "uncited"
        return {
            "answer": answer,
            "status": status,
            "citations": [{"number": n, "source": docs[n - 1]["source"]} for n in cited],
            "sources": [{"text": d["text"][:300], "source": d["source"]} for d in docs],
            "retrieval_time_ms": round(elapsed_ms, 2),
            "provider": provider,
        }

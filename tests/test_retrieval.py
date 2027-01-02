"""Retrieval behaviour, on the offline hashing embedder."""

import os
import subprocess
import sys

import pytest

from app.ingest import Ingester, TFEmbeddingFunction, get_embedding_function
from app.rag import RAGEngine, reciprocal_rank_fusion


def _pad(text):
    return f"{text} This sentence keeps the chunk above the minimum length."


def test_hash_embedding_is_the_same_in_every_process():
    code = (
        "from app.ingest import TFEmbeddingFunction as T;"
        "print(T()._embed('solar panel').nonzero()[0].tolist())"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


def test_rrf_rewards_agreement_between_rankings():
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])[0] == "b"


def test_hybrid_keeps_a_hit_only_bm25_ranks_first(tmp_path, monkeypatch):
    ing = Ingester(str(tmp_path))
    for i in range(20):
        ing.ingest_text(_pad(f"Note number {i} about office supplies."), f"n{i}.txt")
    ing.ingest_text(_pad("Quasar telemetry is archived weekly."), "quasar.txt")
    rag = RAGEngine(str(tmp_path))
    ids = rag.collection.get(include=[])["ids"]
    others = [i for i in ids if not i.startswith("quasar")]
    # Vector search fills its whole candidate list without the right chunk.
    monkeypatch.setattr(rag, "_vector_ranking", lambda query, n: others)
    hits, _ = rag._retrieve("quasar telemetry", k=2)
    assert "quasar.txt" in [hit["source"] for hit in hits]


def test_reingesting_replaces_old_chunks_and_the_keyword_index(tmp_path):
    ing = Ingester(str(tmp_path))
    ing.ingest_text(_pad("The refund window is thirty days. ") * 30, "policy.txt")
    assert ing.count() > 1
    rag = RAGEngine(str(tmp_path))
    rag._retrieve("thirty", mode="bm25")  # builds and caches the keyword index
    for word in ("ninety", "sixty"):
        # Same number of chunks each time, so a size check would miss the edit.
        ing.ingest_text(_pad(f"The refund window is {word} days."), "policy.txt")
        ing.ingest_text(_pad("Delivery takes about one week."), "delivery.txt")
        ing.ingest_text(_pad("Support is open on weekdays."), "support.txt")
        assert ing.count() == 3
        hits, _ = rag._retrieve(word, mode="bm25")
        assert [hit["source"] for hit in hits] == ["policy.txt"]
    assert rag._retrieve("thirty", mode="bm25")[0] == []


def test_empty_store_and_bad_settings(tmp_path, monkeypatch):
    Ingester(str(tmp_path))  # creates the empty collection
    rag = RAGEngine(str(tmp_path))
    assert rag._retrieve("anything") == ([], 0.0)
    with pytest.raises(ValueError, match="mode"):
        rag._retrieve("anything", mode="magic")
    assert isinstance(get_embedding_function(), TFEmbeddingFunction)
    monkeypatch.setenv("EMBEDDER", "magic")
    with pytest.raises(ValueError, match="EMBEDDER"):
        get_embedding_function()


def test_reranker_reorders_only_the_first_candidates(tmp_path, monkeypatch):
    ing = Ingester(str(tmp_path))
    ing.ingest_texts({f"n{i:02}.txt": _pad(f"Invoice number {i}.") for i in range(30)})
    rag = RAGEngine(str(tmp_path))
    with pytest.raises(ValueError, match="RERANK"):
        rag._retrieve("invoice", mode="rerank")
    fused = [h["source"] for h in rag._retrieve("invoice", k=30)[0]]
    seen = []

    class Reverse:
        def score(self, question, passages):
            seen.extend(passages)
            return list(range(len(passages)))

    rag.reranker = Reverse()
    hits = [h["source"] for h in rag._retrieve("invoice", k=30)[0]]
    assert len(seen) == 20
    assert sorted(hits) == sorted(fused)
    assert hits[20:] == fused[20:]
    assert hits[:20] != fused[:20]

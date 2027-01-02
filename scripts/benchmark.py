#!/usr/bin/env python3
"""Benchmark retrieval on public datasets, downloaded on first use.

- squad:   SQuAD 1.1 dev. Every one of its 2,067 paragraphs is a document.
- scifact: the BEIR SciFact test set. 300 scientific claims, 5,183 abstracts.

Documents are ranked by their best passage.

    RERANK=on python scripts/benchmark.py --out results/squad-onnx.json
    RERANK=on python scripts/benchmark.py --dataset scifact --out results/scifact-onnx.json
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.ingest import Ingester  # noqa: E402
from app.rag import RETRIEVAL_MODES, RAGEngine  # noqa: E402

SQUAD_URL = (
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json"
)
SCIFACT_FILES = {
    "corpus.parquet": "scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries.parquet": "scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "qrels.tsv": "scifact-qrels/resolve/main/test.tsv",
}


def download(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_squad(path="data/squad-dev-v1.1.json"):
    with open(download(SQUAD_URL, path), encoding="utf-8") as fh:
        articles = json.load(fh)["data"]
    docs, questions = {}, []
    for article in articles:
        for i, para in enumerate(article["paragraphs"]):
            source = f"{article['title']}#{i}"
            docs[source] = para["context"]
            questions += [(qa["question"], {source}) for qa in para["qas"]]
    return docs, questions


def load_scifact(folder="data/scifact"):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("SciFact needs pyarrow: pip install -r requirements-dev.txt")
    paths = {
        name: download(f"https://huggingface.co/datasets/BeIR/{url}", f"{folder}/{name}")
        for name, url in SCIFACT_FILES.items()
    }
    docs = {
        row["_id"]: f"{row['title']}\n{row['text']}"
        for row in pq.read_table(paths["corpus.parquet"]).to_pylist()
    }
    claims = {r["_id"]: r["text"] for r in pq.read_table(paths["queries.parquet"]).to_pylist()}
    relevant = {}
    with open(paths["qrels.tsv"], encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return docs, [(claims[claim], gold) for claim, gold in relevant.items()]


def score(sources, gold):
    """Metrics for one question, from its ranked sources (repeats are ignored)."""
    ranked = list(dict.fromkeys(sources))
    first = next((r for r, s in enumerate(ranked, 1) if s in gold), None)
    dcg = sum(1 / math.log2(r + 1) for r, s in enumerate(ranked[:10], 1) if s in gold)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(gold), 10) + 1))
    return {
        "recall@1": len(gold & set(ranked[:1])) / len(gold),
        "recall@5": len(gold & set(ranked[:5])) / len(gold),
        "mrr@10": 1 / first if first and first <= 10 else 0.0,
        "ndcg@10": dcg / ideal,
    }


def mean(values):
    return sum(values) / len(values)


def ci95(values, seed=0, rounds=1000):
    """Percentile bootstrap over questions."""
    rng = random.Random(seed)
    boot = sorted(mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return [boot[int(0.025 * rounds)], boot[int(0.975 * rounds)]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["squad", "scifact"], default="squad")
    parser.add_argument("--questions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out")
    args = parser.parse_args()

    docs, questions = load_squad() if args.dataset == "squad" else load_scifact()
    questions = random.Random(args.seed).sample(questions, min(args.questions, len(questions)))
    with tempfile.TemporaryDirectory() as store:
        ingester = Ingester(store)
        ingester.ingest_texts(docs)
        rag = RAGEngine(store)
        modes = [m for m in RETRIEVAL_MODES if m != "rerank" or rag.reranker]
        report = {
            "dataset": args.dataset,
            "embedder": os.getenv("EMBEDDER", "auto"),
            "documents": len(docs),
            "chunks": ingester.count(),
            "questions": len(questions),
            "seed": args.seed,
            "modes": {},
        }
        per_question = {}
        rag._retrieve("warm up")
        for mode in modes:
            rows, times = [], []
            for question, gold in questions:
                start = time.perf_counter()
                hits, _ = rag._retrieve(question, k=50, mode=mode)
                times.append((time.perf_counter() - start) * 1000)
                rows.append(score([h["source"] for h in hits], gold))
            per_question[mode] = rows
            times.sort()
            summary = {name: mean([r[name] for r in rows]) for name in rows[0]}
            for name in ("recall@1", "ndcg@10"):
                summary[f"{name}_ci95"] = ci95([r[name] for r in rows])
            summary["ms_median"] = times[len(times) // 2]
            summary["ms_p95"] = times[int(0.95 * len(times))]
            report["modes"][mode] = summary
        if "rerank" in per_question:
            pairs = list(zip(per_question["rerank"], per_question["hybrid"], strict=True))
            report["rerank_minus_hybrid_ci95"] = {
                name: ci95([a[name] - b[name] for a, b in pairs])
                for name in ("recall@1", "ndcg@10")
            }
        rag.close()

    print(f"{len(docs)} documents, {report['chunks']} chunks, {len(questions)} questions")
    print(
        "| mode | recall@1 (95% CI) | recall@5 | MRR@10 | nDCG@10 (95% CI) | median ms | p95 ms |"
    )
    print("| --- | --- | ---: | ---: | --- | ---: | ---: |")
    for mode, m in report["modes"].items():
        r1, nd = m["recall@1_ci95"], m["ndcg@10_ci95"]
        print(
            f"| {mode} | {m['recall@1']:.3f} ({r1[0]:.3f}-{r1[1]:.3f}) | {m['recall@5']:.3f} "
            f"| {m['mrr@10']:.3f} | {m['ndcg@10']:.3f} ({nd[0]:.3f}-{nd[1]:.3f}) "
            f"| {m['ms_median']:.0f} | {m['ms_p95']:.0f} |"
        )
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Benchmark retrieval on SQuAD 1.1 dev (CC BY-SA 4.0, downloaded on first use).

Every one of the 2,067 paragraphs is a document. A question counts as answered
at k when its own paragraph is among the first k distinct sources returned.

    EMBEDDER=onnx python scripts/benchmark.py --out results/squad-onnx.json
"""

import argparse
import json
import os
import random
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.ingest import Ingester  # noqa: E402
from app.rag import RETRIEVAL_MODES, RAGEngine  # noqa: E402

SQUAD_URL = (
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
    "master/dataset/dev-v1.1.json"
)


def load_squad(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(SQUAD_URL, path)
    with open(path, encoding="utf-8") as fh:
        articles = json.load(fh)["data"]
    docs, questions = {}, []
    for article in articles:
        for i, para in enumerate(article["paragraphs"]):
            source = f"{article['title']}#{i}"
            docs[source] = para["context"]
            questions += [(qa["question"], source) for qa in para["qas"]]
    return docs, questions


def rank_of(sources, gold):
    distinct = list(dict.fromkeys(sources))
    return distinct.index(gold) + 1 if gold in distinct else None


def summarize(ranks, seed=0, rounds=1000):
    n = len(ranks)
    hits = [1 if r == 1 else 0 for r in ranks]
    rng = random.Random(seed)
    boot = sorted(sum(rng.choices(hits, k=n)) / n for _ in range(rounds))
    return {
        "recall@1": sum(hits) / n,
        "recall@1_ci95": [boot[int(0.025 * rounds)], boot[int(0.975 * rounds)]],
        "recall@5": sum(1 for r in ranks if r and r <= 5) / n,
        "mrr@10": sum(1 / r for r in ranks if r and r <= 10) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/squad-dev-v1.1.json")
    parser.add_argument("--questions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out")
    args = parser.parse_args()

    docs, questions = load_squad(args.data)
    questions = random.Random(args.seed).sample(questions, min(args.questions, len(questions)))
    with tempfile.TemporaryDirectory() as store:
        ingester = Ingester(store)
        for source, text in docs.items():
            ingester.ingest_text(text, source)
        rag = RAGEngine(store)
        report = {
            "dataset": "SQuAD 1.1 dev",
            "embedder": os.getenv("EMBEDDER", "auto"),
            "documents": len(docs),
            "chunks": ingester.count(),
            "questions": len(questions),
            "seed": args.seed,
            "modes": {},
        }
        for mode in RETRIEVAL_MODES:
            ranks = []
            for question, gold in questions:
                hits, _ = rag._retrieve(question, k=20, mode=mode)
                ranks.append(rank_of([h["source"] for h in hits], gold))
            report["modes"][mode] = summarize(ranks)
        rag.close()

    print(f"{report['documents']} documents, {report['chunks']} chunks, {len(questions)} questions")
    print("| mode | recall@1 (95% CI) | recall@5 | MRR@10 |\n| --- | --- | ---: | ---: |")
    for mode, m in report["modes"].items():
        lo, hi = m["recall@1_ci95"]
        print(
            f"| {mode} | {m['recall@1']:.3f} ({lo:.3f}-{hi:.3f}) "
            f"| {m['recall@5']:.3f} | {m['mrr@10']:.3f} |"
        )
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")


if __name__ == "__main__":
    main()

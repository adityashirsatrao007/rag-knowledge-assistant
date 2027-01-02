#!/usr/bin/env python3
"""Measure answers and citations, not just retrieval.

Eight of SQuAD's 48 articles are left out of the index. Questions about the other
40 should be answered and cited. Questions about the eight should be declined.

    python scripts/evaluate_answers.py --out results/answers-extractive.json
    LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:1.5b \
        python scripts/evaluate_answers.py --questions 100 --out results/answers-llm.json

``--split tune`` uses different questions. Settings such as MIN_COVERAGE are chosen
there, and reported on ``test``.
"""

import argparse
import json
import os
import random
import re
import string
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark import SQUAD_URL, ci95, download, mean  # noqa: E402

from app.ingest import Ingester  # noqa: E402
from app.rag import RAGEngine  # noqa: E402

HELD_OUT = 8


def normalize(text):
    """SQuAD's own normalisation: case, punctuation, articles and spacing."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains_answer(answer, golds):
    padded = f" {normalize(re.sub(r'\[\d+\]', ' ', answer))} "
    return any(f" {normalize(g)} " in padded for g in golds if normalize(g))


def load(seed):
    with open(download(SQUAD_URL, "data/squad-dev-v1.1.json"), encoding="utf-8") as fh:
        articles = json.load(fh)["data"]
    random.Random(seed).shuffle(articles)
    docs, covered, uncovered = {}, [], []
    for n, article in enumerate(articles):
        for i, para in enumerate(article["paragraphs"]):
            source = f"{article['title']}#{i}"
            if n >= HELD_OUT:
                docs[source] = para["context"]
            for qa in para["qas"]:
                golds = [a["text"] for a in qa["answers"]]
                (uncovered if n < HELD_OUT else covered).append((qa["question"], source, golds))
    return docs, covered, uncovered


def pick(questions, count, split, seed):
    """Two samples that share no question."""
    sample = random.Random(seed).sample(questions, 2 * count)
    return sample[:count] if split == "tune" else sample[count:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=200, help="of each kind")
    parser.add_argument("--split", choices=["tune", "test"], default="test")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out")
    args = parser.parse_args()

    docs, covered, uncovered = load(args.seed)
    covered = pick(covered, args.questions, args.split, args.seed)
    uncovered = pick(uncovered, args.questions, args.split, args.seed)
    with tempfile.TemporaryDirectory() as store:
        Ingester(store).ingest_texts(docs)
        rag = RAGEngine(
            store,
            llm_api_key=os.getenv("OPENAI_API_KEY"),
            llm_base_url=os.getenv("LLM_BASE_URL"),
            llm_model=os.getenv("LLM_MODEL"),
        )
        rows, examples, providers = [], [], set()
        for question, source, golds in covered:
            result = rag.answer(question)
            providers.add(result["provider"])
            answered = result["status"] != "not_covered"
            rows.append(
                {
                    "right_paragraph_retrieved": source in [s["source"] for s in result["sources"]],
                    "answered": answered,
                    "contains_right_answer": answered and contains_answer(result["answer"], golds),
                    "has_citation": bool(result["citations"]),
                    "cites_right_paragraph": source in [c["source"] for c in result["citations"]],
                }
            )
            examples.append(
                {"question": question, "expected": golds[0], "answer": result["answer"]}
            )
        declined = []
        for question, _, _ in uncovered:
            result = rag.answer(question)
            providers.add(result["provider"])
            declined.append(result["status"] == "not_covered")
            examples.append({"question": question, "expected": None, "answer": result["answer"]})
        rag.close()

    def summary(values):
        values = [float(v) for v in values]
        return {"value": mean(values), "ci95": ci95(values)}

    report = {
        "dataset": "squad, 8 of 48 articles held out",
        "split": args.split,
        "seed": args.seed,
        "embedder": os.getenv("EMBEDDER", "auto"),
        "rerank": os.getenv("RERANK", "off"),
        # More than one provider means some LLM calls failed and were quoted instead.
        "providers": sorted(providers),
        "questions_per_kind": args.questions,
        "covered": {name: summary(r[name] for r in rows) for name in rows[0]},
        "not_covered": {"declined": summary(declined)},
    }
    print(json.dumps(report, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({**report, "examples": examples}, fh, indent=2, ensure_ascii=False)
            fh.write("\n")


if __name__ == "__main__":
    main()

# RAG Knowledge Assistant

Ask questions about your own documents and get answers that cite the passage they came from, or a clear "not covered".

[![CI](https://github.com/adityashirsatrao007/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/adityashirsatrao007/rag-knowledge-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[Try the live demo](https://adityashirsatrao007.github.io/rag-demo/)**: ask 48 Wikipedia articles, or your own PDF, a question. It runs in your browser.

![The live demo answering "Where did Nikola Tesla die?" with "New Yorker Hotel" and a link to the source paragraph](figures/demo.png)

**What's measured here** ([details](#evaluation))

| | |
| --- | --- |
| Right paragraph ranked first, 1,000 SQuAD questions | 75.2% with BM25, 75.7% with hybrid search, **88.6% with reranking** |
| Right paragraph in the top five | **98.2%** |
| Questions the documents don't cover, declined | **88%** with a local 3B model |

Built with FastAPI, Chroma, BM25, ONNX Runtime and Docker. No torch needed.

## How it works

```
documents ─▶ chunks ─▶ MiniLM embeddings ─▶ Chroma

question ─┬▶ vector search ─┐
          └▶ BM25 search ───┴▶ rank fusion ─▶ cross-encoder ─▶ LLM ─▶ citation check ─▶ answer
                                              (RERANK=on)
```

- **Search** ([`app/rag.py`](app/rag.py)): vector and BM25 results are merged with reciprocal rank fusion, which needs no score calibration.
- **Reranking** ([`app/rerank.py`](app/rerank.py)): a cross-encoder reads the question with each of the top 20 passages and reorders them.
- **Citations** ([`app/answers.py`](app/answers.py)): the LLM sees numbered passages and cites them as `[1]`. Numbers that match no passage are removed, and an answer left with none is marked `uncited`. This proves the cited passage was retrieved, not that it supports the sentence.
- **No LLM needed**: without one, the service quotes the best-matching sentence, or declines when the passages share too little with the question.

## Quick start

With Docker, on the sample documents in `data/`:

```bash
docker compose up --build
```

Or with Python 3.12 (the first start downloads a 79 MB embedding model):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

Then ask:

```bash
curl -X POST localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the revenue share model?"}'
```

```json
{
  "answer": "The revenue share model is 70% to the host and 30% to the platform for marketplace transactions. [1]",
  "status": "answered",
  "citations": [{"number": 1, "source": "sample_docs/business.txt"}],
  "sources": ["..."],
  "retrieval_time_ms": 14.2,
  "provider": "extractive-fallback"
}
```

`status` is `answered`, `uncited` or `not_covered`. Interactive API docs are at `/docs`.

To use your own documents, put `.txt`, `.md` or `.pdf` files in `data/` and call `POST /ingest?path=data`, or run `python scripts/ingest.py --path <folder>`.

To use an LLM, set `OPENAI_API_KEY`, or point at any OpenAI-compatible server, such as a local Ollama:

```bash
RERANK=on LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:3b uvicorn app.main:app
```

## Evaluation

### Retrieval

Two public datasets with the same embedding model (all-MiniLM-L6-v2). Brackets are 95% bootstrap intervals.

**SQuAD 1.1 dev**: 1,000 questions, each looking for its own paragraph among 2,067.

| Search | Recall@1 | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | ---: | ---: | --- |
| vector only | 0.647 (0.619 to 0.677) | 0.889 | 0.754 | 0.799 (0.781 to 0.817) |
| BM25 only | 0.752 (0.725 to 0.778) | 0.911 | 0.823 | 0.855 (0.837 to 0.871) |
| hybrid | 0.757 (0.730 to 0.784) | 0.948 | 0.843 | 0.876 (0.862 to 0.891) |
| **hybrid + reranker** | 0.886 (0.865 to 0.905) | 0.982 | 0.928 | 0.943 (0.932 to 0.953) |

**SciFact** (BEIR test set): 300 scientific claims, looking for the evidence among 5,183 abstracts.

| Search | Recall@1 | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | ---: | ---: | --- |
| vector only | 0.503 (0.449 to 0.561) | 0.747 | 0.628 | 0.671 (0.628 to 0.717) |
| BM25 only | 0.481 (0.425 to 0.546) | 0.686 | 0.590 | 0.625 (0.582 to 0.676) |
| hybrid | 0.536 (0.484 to 0.596) | 0.754 | 0.655 | 0.694 (0.652 to 0.740) |
| **hybrid + reranker** | 0.563 (0.511 to 0.623) | 0.774 | 0.672 | 0.707 (0.666 to 0.752) |

- On SQuAD the reranker puts the right paragraph first 12.9 points more often than hybrid search (95% interval 10.3 to 15.5).
- On SciFact it makes no clear difference: the interval for the nDCG@10 gain (-0.011 to 0.037) includes zero. The reranker was trained on web search questions, not scientific claims.
- SQuAD questions were written while looking at the paragraph, so they share words with it. That flatters BM25 compared with real user questions.
- This BM25 is simpler than the one in the [BEIR paper](https://arxiv.org/abs/2104.08663), which reports nDCG@10 of 0.665 on SciFact. It has no stemming and searches 700-character chunks.
- Reranking costs time: a median of 483 ms per SQuAD question on a 4-core CPU, against 67 ms for hybrid search (200 questions). That is why it is off by default.
- Without the embedding model, the offline hashing embedder (`EMBEDDER=hash`) drags hybrid recall@1 down to 0.515, below plain BM25. It exists for tests.

### Answers and citations

Eight of SQuAD's 48 articles are left out of the index. Questions about the rest should be answered and cited, and questions about those eight should be declined.

| | No LLM (quotes a sentence) | Qwen2.5-3B, 4-bit, on a CPU |
| --- | --- | --- |
| Questions | 200 covered, 200 not | 75 covered, 75 not |
| Right answer, of covered questions | 70% (63 to 76) | 75% (64 to 84) |
| Cites the right paragraph, of covered questions | 78% (72 to 84) | 88% (81 to 95) |
| Attempts an answer, of covered questions | 84% (78 to 89) | 96% (91 to 100) |
| Declines, of questions not covered | 86% (82 to 91) | 88% (80 to 95) |

The model column has fewer questions, so its intervals are wide and mostly overlap with plain quoting. The model answers more often, and when it should have declined it usually leaned on a loosely related passage. In a few replies it gave only a citation, and the service quoted a sentence instead.

"Right answer" means the reply contains SQuAD's answer text, so a correct paraphrase counts as wrong. The cut-off for declining without an LLM, and the LLM prompt, were chosen on separate questions (`--split tune`). Every reply is in [`results/`](results/).

### Reproduce it

```bash
pip install -r requirements-dev.txt
RERANK=on python scripts/benchmark.py --out results/squad-onnx.json
RERANK=on python scripts/benchmark.py --dataset scifact --out results/scifact-onnx.json
RERANK=on python scripts/evaluate_answers.py --out results/answers-extractive.json
RERANK=on LLM_BASE_URL=... LLM_MODEL=... python scripts/evaluate_answers.py --questions 75 --out results/answers-llm.json
```

The datasets download on first use. Vector search is approximate, so numbers can move in the third decimal.

`scripts/evaluate.py` is a quick hit-rate check for your own documents and questions (`data/eval_questions.json`).

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `EMBEDDER` | `auto` | `auto` and `onnx` both run all-MiniLM-L6-v2, `auto` through `sentence-transformers` if you install it. `hash` needs no download. |
| `RERANK` | `off` | `on` adds the cross-encoder (91 MB download). |
| `OPENAI_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | none | The LLM. Without a key or URL, answers are quotes. |
| `DATA_DIR` | `./data` | The only folder `/ingest` can read. Indexed on first start. |
| `STORE_PATH` | `./chroma_db` | Where Chroma keeps its index. |

Use the same `EMBEDDER` for ingesting and asking. To switch, delete the store and ingest again.

## Live demo

[The demo](https://adityashirsatrao007.github.io/rag-demo/) is a static page, so it
needs no server or API key. [`demo/rag.js`](demo/rag.js) ports the chunking, BM25 and
rank fusion above to JavaScript, and quantized all-MiniLM-L6-v2 and DistilBERT models
run in the browser (about 90 MB, downloaded once). It does not run the FastAPI service
or an LLM: a reader model copies the answer out of a retrieved passage.

Measured on the demo's own code ([`results/demo.json`](results/demo.json)):

| Check | Result |
| --- | ---: |
| Right paragraph in the top 5, hybrid (1,000 SQuAD questions) | 0.921 |
| Answer matches exactly (200 of those questions) | 0.605 |
| Answerable questions wrongly declined (same 200) | 0.095 |
| Off-topic questions declined (20 written by hand) | 0.80 |

Retrieval is a little below the SQuAD hybrid row because the models are quantized and the
question sample differs. The cut-off for declining was tuned with the same 20 off-topic
questions, so expect less on new ones.

```bash
npm install --no-save @huggingface/transformers@4.4.0
node scripts/build_demo.mjs data/squad-dev-v1.1.json  # rebuild the index and results
python -m http.server --directory demo                # open http://localhost:8000
```

The indexed text in `demo/data/` is from SQuAD 1.1 (CC BY-SA 4.0), not MIT.

## Limits

- The API has no login or rate limit. Put it behind something that does before exposing it.
- Every caller can search every document.
- BM25 is held in memory and rebuilt when documents change, which suits thousands of chunks, not millions.
- Scanned PDFs have no text to index.

## Development

```bash
ruff check . && pytest   # offline, no model downloads
```

```
app/       API, ingestion, retrieval, reranking, citations
scripts/   ingest, benchmark, evaluate_answers, evaluate, build_demo
demo/      browser demo
results/   benchmark output
tests/     run in CI
```

## License

[MIT](LICENSE). SQuAD and SciFact have their own licences.

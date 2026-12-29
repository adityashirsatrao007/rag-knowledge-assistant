<div align="center">

# RAG Knowledge Assistant

**Retrieval-Augmented Generation over your documents, with grounded citations.**

> **⚡ Impact:** runs offline with no model downloads or API keys · hybrid BM25 + dense (Chroma) · every answer grounded with source citations

FastAPI · Chroma · sentence-transformers · BM25 hybrid retrieval · Docker

[![CI](https://github.com/adityashirsatrao007/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/adityashirsatrao007/rag-knowledge-assistant/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[Try the live demo](https://adityashirsatrao007.github.io/rag-demo/)**: ask 48 Wikipedia articles, or your own PDF, a question. It runs in your browser.

</div>

A production-shaped RAG service that chunks and embeds documents into a **Chroma** vector store, retrieves with **hybrid search (dense + BM25)** to answer questions, and returns every answer with **citations back to the source document**.

Works offline out of the box: it prefers `sentence-transformers` embeddings when installed, and falls back to a zero-download hashing embedder so the full pipeline runs with no model downloads or API keys. Plug in any OpenAI-compatible endpoint (`OPENAI_API_KEY` / `LLM_BASE_URL`) for LLM-backed answers.

![Curved library walls of books around a staircase, standing in for retrieval across a document corpus](figures/retrieval-corpus.jpg)

*Image: StockSnap.io, released under CC0.*

## Features

- **Hybrid retrieval** — vector similarity and BM25 keyword scoring, combined with reciprocal rank fusion ([measured below](#evaluation))
- **Grounded answers** — every response carries source citations
- **Pluggable LLM layer** — OpenAI, any OpenAI-compatible API, or a free local extractive answerer
- **Retrieval benchmark** — `scripts/benchmark.py` scores vector, BM25 and hybrid search on 1,000 SQuAD questions
- **Production shape** — FastAPI service, Docker + docker-compose, tests in CI

## Architecture

```
docs/ ──▶ chunker ──▶ embedder ──▶ Chroma vector store
                                       │
ask ──▶ retrieve (vector + BM25) ──▶ rank fusion ──▶ LLM ──▶ answer + citations
```

## Quick start

```bash
cd rag-knowledge-assistant

# 1. (Optional) embed your own PDFs/txt into the vector store
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/ingest.py --path ./data/sample_docs --store ./chroma_db

# 2. Run the API (free local answer mode, no API key needed)
uvicorn app.main:app --reload

# 3. Ask a question
curl -X POST localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the revenue share model?"}'

# 4. Run the evaluation suite
python scripts/evaluate.py --store ./chroma_db
```

Or run everything with Docker:

```bash
docker compose up --build
```

Set `OPENAI_API_KEY` (or `LLM_BASE_URL` for any OpenAI-compatible endpoint) to use a real LLM. Without it the API falls back to an extractive answerer so the project is always demonstrable.

## Evaluation

1,000 questions sampled from SQuAD 1.1 dev, searched against all 2,067 of its
paragraphs. A question counts when its own paragraph is found.

| Embedder | Search | Recall@1 (95% interval) | Recall@5 | MRR@10 |
| --- | --- | --- | ---: | ---: |
| any | BM25 only | 0.752 (0.725 to 0.778) | 0.911 | 0.823 |
| all-MiniLM-L6-v2 | vector only | 0.647 (0.619 to 0.677) | 0.890 | 0.754 |
| all-MiniLM-L6-v2 | **hybrid** | **0.756 (0.730 to 0.784)** | **0.948** | **0.842** |
| offline hashing | vector only | 0.412 (0.381 to 0.443) | 0.601 | 0.492 |
| offline hashing | hybrid | 0.513 (0.481 to 0.546) | 0.740 | 0.620 |

- With a real embedding model, hybrid search finds the right paragraph in the top
  five more often than either method alone. At rank one it only ties BM25.
- The offline hashing embedder is a convenience for running without downloads. It
  drags hybrid search below plain BM25, so don't use it where quality matters.
- SQuAD questions were written while looking at the paragraph, so they share words
  with it. That favours BM25 more than real user questions would.

```bash
EMBEDDER=onnx python scripts/benchmark.py --out results/squad-onnx.json
```

The script downloads SQuAD (CC BY-SA 4.0) on first use. Raw results are in
[`results/`](results/).

### Choosing the embedder

| `EMBEDDER` | What runs |
| --- | --- |
| `auto` (default) | all-MiniLM-L6-v2 if `sentence-transformers` is installed, otherwise hashing |
| `onnx` | all-MiniLM-L6-v2 through ONNX Runtime, without torch (79 MB download). With `tokenizers` 1.0 it fails on Chroma 1.5.9; use `pip install "tokenizers<0.22"` |
| `hash` | Offline hashing, no download |

Use the same setting for ingesting and asking. Stores built with the hashing
embedder before this setting existed need to be ingested again.

`scripts/evaluate.py` is a quick check of your own documents: it reports hit-rate
on `data/eval_questions.json`, which starts with 3 questions over the 2 sample files.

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

Retrieval is a little below the table above because the models are quantized and the
question sample differs. The cut-off for declining was tuned with the same 20 off-topic
questions, so expect less on new ones.

```bash
npm install --no-save @huggingface/transformers@4.4.0
node scripts/build_demo.mjs data/squad-dev-v1.1.json  # rebuild the index and results
python -m http.server --directory demo                # open http://localhost:8000
```

The indexed text in `demo/data/` is from SQuAD 1.1 (CC BY-SA 4.0), not MIT.

## Project layout

```
app/                 FastAPI application (ingest, ask, RAG orchestration)
demo/                Live demo that runs in the browser
scripts/             CLI entry points (ingest, evaluate, benchmark, build_demo)
results/             Benchmark output
data/                sample documents + evaluation question set
tests/               RAG and retrieval tests (run in CI)
```

## License

[MIT](LICENSE)

## Contributing

Contributions are welcome! For significant changes, please open an issue first to discuss the proposal.

1. Fork the repository and create a feature branch.
2. Make your changes (add tests where applicable).
3. Ensure the CI workflow passes.
4. Open a pull request with a clear description.

This project is released under the MIT License — see [`LICENSE`](LICENSE).

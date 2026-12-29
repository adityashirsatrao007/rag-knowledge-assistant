// Runs the models off the main thread, so the page stays responsive.
import { env, pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/dist/transformers.min.js";
import {
  DIM, EMBED_MODEL, MIN_SIMILARITY, MIN_SIMILARITY_OWN, READER_MODEL,
  chunk, createIndex, readAnswer,
} from "./rag.js";

env.allowLocalModels = false;

const load = (task, model, name) => {
  const files = new Map();
  return pipeline(task, model, {
    dtype: "q8",
    progress_callback: (p) => {
      if (p.status !== "progress") return;
      files.set(p.file, p);
      let loaded = 0;
      let total = 0;
      for (const f of files.values()) {
        loaded += f.loaded;
        total += f.total;
      }
      postMessage({ type: "progress", name, loaded, total });
    },
  });
};

let embedder;
let reader;
const getEmbedder = () => (embedder ??= load("feature-extraction", EMBED_MODEL, "search"));
const getReader = () => (reader ??= load("question-answering", READER_MODEL, "answer"));

async function embed(text) {
  const model = await getEmbedder();
  return (await model(text, { pooling: "mean", normalize: true })).data;
}

async function get(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
  return response;
}

const indexes = {};
const library = (async () => {
  const [chunks, vectors] = await Promise.all([
    get("data/chunks.json").then((r) => r.json()),
    get("data/vectors.bin").then((r) => r.arrayBuffer()),
  ]);
  indexes.library = createIndex(
    chunks.map(([source, text]) => ({ source, text })),
    new Int8Array(vectors),
  );
})();
library.catch(() => {}); // reported when a question needs it

const handlers = {
  async warm() {
    await Promise.all([library, getEmbedder()]);
    return {};
  },
  async ingest({ files }) {
    const chunks = files.flatMap(({ name, text }) =>
      chunk(text).map((t) => ({ source: name, text: t })));
    if (!chunks.length) throw new Error("No readable text found. Scanned PDFs have no text to search.");
    const vectors = new Float32Array(chunks.length * DIM);
    for (const [i, { text }] of chunks.entries()) {
      vectors.set(await embed(text), i * DIM);
      postMessage({ type: "progress", name: "ingest", loaded: i + 1, total: chunks.length });
    }
    indexes.own = createIndex(chunks, vectors);
    return { chunks: chunks.length };
  },
  async search({ corpus, question, mode }) {
    if (corpus === "library") await library;
    const vector = await embed(question);
    const threshold = corpus === "own" ? MIN_SIMILARITY_OWN : MIN_SIMILARITY;
    const start = performance.now();
    const hits = indexes[corpus].search(question, vector, { mode });
    return {
      hits,
      ms: performance.now() - start,
      covered: Math.max(...hits.map((h) => h.similarity)) >= threshold,
    };
  },
  async answer({ question, hits }) {
    return readAnswer(await getReader(), question, hits);
  },
};

onmessage = async ({ data: { id, action, ...input } }) => {
  try {
    postMessage({ type: "result", id, value: await handlers[action](input) });
  } catch (error) {
    // A failed download must not be remembered, or a retry could never work.
    embedder = action === "answer" ? embedder : undefined;
    reader = action === "answer" ? undefined : reader;
    postMessage({ type: "error", id, message: error.message });
  }
};

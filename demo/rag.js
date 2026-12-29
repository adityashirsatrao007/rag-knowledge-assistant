// Browser port of the retrieval in app/ingest.py and app/rag.py: the same
// chunking, BM25 (rank_bm25's BM25Okapi) and reciprocal rank fusion.
// Shared by the demo page and by scripts/build_demo.mjs.

const RRF_K = 60;
const CANDIDATES = 50;

export const EMBED_MODEL = "Xenova/all-MiniLM-L6-v2";
export const READER_MODEL = "Xenova/distilbert-base-cased-distilled-squad";
export const DIM = 384;

export function tokenize(text) {
  return text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [];
}

export function chunk(text, size = 700, overlap = 120) {
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    let end = Math.min(start + size, text.length);
    if (end < text.length) {
      const window = text.slice(start, end);
      const cut = Math.max(window.lastIndexOf("."), window.lastIndexOf("\n"));
      if (cut > size / 2) end = start + cut + 1;
    }
    chunks.push(text.slice(start, end).trim());
    if (end >= text.length) break;
    start = end - overlap;
  }
  return chunks.filter((c) => c.length > 40);
}

export function buildBm25(texts, k1 = 1.5, b = 0.75, epsilon = 0.25) {
  const postings = new Map();
  const lengths = texts.map((text, doc) => {
    const tokens = tokenize(text);
    const counts = new Map();
    for (const t of tokens) counts.set(t, (counts.get(t) ?? 0) + 1);
    for (const [t, n] of counts) {
      if (!postings.has(t)) postings.set(t, []);
      postings.get(t).push([doc, n]);
    }
    return tokens.length;
  });
  const n = texts.length;
  const average = lengths.reduce((sum, l) => sum + l, 0) / n;
  const idf = new Map();
  let total = 0;
  for (const [t, docs] of postings) {
    const value = Math.log(n - docs.length + 0.5) - Math.log(docs.length + 0.5);
    idf.set(t, value);
    total += value;
  }
  // Words in more than half the documents get a small positive weight instead.
  const floor = (epsilon * total) / idf.size;
  for (const [t, value] of idf) if (value < 0) idf.set(t, floor);

  return (query) => {
    const scores = new Float64Array(n);
    for (const t of tokenize(query)) {
      for (const [doc, count] of postings.get(t) ?? []) {
        const norm = k1 * (1 - b + (b * lengths[doc]) / average);
        scores[doc] += (idf.get(t) * count * (k1 + 1)) / (count + norm);
      }
    }
    return scores;
  };
}

function top(scores, n) {
  return Array.from(scores.keys())
    .sort((a, b) => scores[b] - scores[a])
    .slice(0, n);
}

function rrf(rankings) {
  const scores = new Map();
  for (const ranking of rankings) {
    ranking.forEach((doc, i) => {
      scores.set(doc, (scores.get(doc) ?? 0) + 1 / (RRF_K + i + 1));
    });
  }
  return [...scores.keys()].sort((a, b) => scores.get(b) - scores.get(a));
}

/** chunks: [{source, text}], vectors: Int8Array or Float32Array, DIM per chunk. */
export function createIndex(chunks, vectors) {
  const bm25 = buildBm25(chunks.map((c) => c.text));
  return {
    chunks,
    /** Returns [{source, text, similarity, vectorRank, bm25Rank}], best first. */
    search(query, queryVector, { k = 5, mode = "hybrid" } = {}) {
      const similarity = new Float64Array(chunks.length);
      for (let i = 0; i < chunks.length; i++) {
        let dot = 0;
        let norm = 0;
        for (let j = 0; j < DIM; j++) {
          const v = vectors[i * DIM + j];
          dot += v * queryVector[j];
          norm += v * v;
        }
        similarity[i] = dot / Math.sqrt(norm || 1);
      }
      const byVector = top(similarity, CANDIDATES);
      const keyword = bm25(query);
      const byKeyword = top(keyword, CANDIDATES).filter((i) => keyword[i] > 0);
      const rankings = [];
      if (mode !== "bm25") rankings.push(byVector);
      if (mode !== "vector") rankings.push(byKeyword);
      return rrf(rankings)
        .slice(0, k)
        .map((i) => ({
          ...chunks[i],
          similarity: similarity[i],
          vectorRank: byVector.indexOf(i) + 1,
          bm25Rank: byKeyword.indexOf(i) + 1,
        }));
    },
  };
}

/** Below this similarity to the best passage, the question is treated as not covered. */
export const MIN_SIMILARITY = 0.42;
/** Looser for a visitor's own files, where questions are vaguer ("What did they build?"). */
export const MIN_SIMILARITY_OWN = 0.25;
const MAX_ANSWER_TOKENS = 20;

/**
 * Read every passage and return {answer, passage} for the strongest span.
 *
 * This compares raw logits. The library's question-answering pipeline turns them
 * into probabilities within one passage, which can't be compared across passages.
 */
export async function readAnswer(reader, question, passages) {
  const { tokenizer, model } = reader;
  let best = { score: -Infinity };
  for (const [i, { text }] of passages.entries()) {
    const inputs = tokenizer(question, { text_pair: text, truncation: true });
    const output = await model(inputs);
    const starts = output.start_logits.data;
    const ends = output.end_logits.data;
    const ids = Array.from(inputs.input_ids.data, Number);
    const last = ids.length - 1; // the closing separator
    const first = ids.indexOf(tokenizer.sep_token_id) + 1;
    for (let a = first; a < last; a++) {
      for (let b = a; b < Math.min(a + MAX_ANSWER_TOKENS, last); b++) {
        const score = starts[a] + ends[b] - Math.log(i + 1);
        if (score > best.score) best = { score, passage: i, ids: ids.slice(a, b + 1) };
      }
    }
  }
  if (!best.ids) return null;
  const decoded = tokenizer.decode(best.ids, { skip_special_tokens: true });
  const span = locate(passages[best.passage].text, decoded);
  return { passage: best.passage, answer: span?.text ?? decoded, start: span?.start ?? -1 };
}

/** Decoding loses the original spacing, so find the span in the passage again. */
export function locate(text, decoded) {
  const letters = [...decoded.replace(/\s+/gu, "")];
  if (!letters.length) return null;
  const pattern = letters.map((c) => c.replace(/[\\^$.*+?()[\]{}|/]/u, "\\$&")).join("\\s*");
  const match = new RegExp(pattern, "u").exec(text);
  return match && { text: match[0], start: match.index };
}

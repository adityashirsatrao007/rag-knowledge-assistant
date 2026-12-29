#!/usr/bin/env node
// Build the demo's search index from SQuAD 1.1 dev, then measure the demo's own
// retrieval and reader on the same kind of sample that scripts/benchmark.py uses.
//
//   npm install --no-save @huggingface/transformers@4.4.0
//   node scripts/build_demo.mjs data/squad-dev-v1.1.json

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { pipeline } from "@huggingface/transformers";
import {
  DIM, EMBED_MODEL, MIN_SIMILARITY, READER_MODEL, chunk, createIndex, readAnswer,
} from "../demo/rag.js";

const QUESTIONS = 1000;
const READER_QUESTIONS = 200;
const OFF_TOPIC = [
  "What is the capital of Peru?", "How do I bake sourdough bread?",
  "Who wrote Hamlet?", "What is the price of Bitcoin today?",
  "How many players are on a cricket team?", "What is Python's global interpreter lock?",
  "Who painted the Mona Lisa?", "What is the revenue share model?",
  "How do vaccines get refrigerated in India?", "When was the iPhone released?",
  "What is the best laptop for students?", "Who is the CEO of Tesla Motors?",
  "How tall is Mount Everest?", "What is gradient descent?",
  "When did India gain independence?", "What is the refund policy?",
  "Who won the 2022 FIFA World Cup?", "How does a transformer neural network work?",
  "What is the boiling point of mercury?", "Who discovered penicillin?",
];
const out = new URL("../demo/data/", import.meta.url);

const squad = JSON.parse(readFileSync(process.argv[2], "utf8")).data;
const chunks = [];
const questions = [];
for (const article of squad) {
  const title = article.title.replaceAll("_", " ");
  article.paragraphs.forEach((paragraph, i) => {
    const source = `${title}, paragraph ${i + 1}`;
    for (const text of chunk(paragraph.context)) chunks.push({ source, text });
    for (const qa of paragraph.qas) {
      questions.push({ question: qa.question, source, answers: qa.answers.map((a) => a.text) });
    }
  });
}

const embedder = await pipeline("feature-extraction", EMBED_MODEL, { dtype: "q8" });
const embed = async (text) =>
  (await embedder(text, { pooling: "mean", normalize: true })).data;

mkdirSync(out, { recursive: true });
const vectorFile = new URL("vectors.bin", out);
let vectors = existsSync(vectorFile) ? new Int8Array(readFileSync(vectorFile)) : null;
if (vectors?.length !== chunks.length * DIM) {
  vectors = new Int8Array(chunks.length * DIM);
  for (const [i, { text }] of chunks.entries()) {
    const v = await embed(text);
    const scale = 127 / v.reduce((max, x) => Math.max(max, Math.abs(x)), 0);
    vectors.set(Array.from(v, (x) => Math.round(x * scale)), i * DIM);
  }
  writeFileSync(vectorFile, vectors);
}
writeFileSync(new URL("chunks.json", out), JSON.stringify(chunks.map((c) => [c.source, c.text])));

// Small seeded generator (mulberry32), so the sample is the same on every run.
let seed = 13;
const random = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
for (let i = questions.length - 1; i > 0; i--) {
  const j = Math.floor(random() * (i + 1));
  [questions[i], questions[j]] = [questions[j], questions[i]];
}
const sample = questions.slice(0, QUESTIONS);

const index = createIndex(chunks, vectors);
const report = {
  dataset: "SQuAD 1.1 dev", chunks: chunks.length, questions: sample.length, modes: {},
};
const queryVectors = [];
for (const { question } of sample) queryVectors.push(await embed(question));
for (const mode of ["vector", "bm25", "hybrid"]) {
  const ranks = sample.map(({ question, source }, i) => {
    const hits = index.search(question, queryVectors[i], { k: 20, mode });
    return [...new Set(hits.map((h) => h.source))].indexOf(source) + 1;
  });
  const share = (test) => ranks.filter(test).length / ranks.length;
  report.modes[mode] = {
    "recall@1": share((r) => r === 1),
    "recall@5": share((r) => r > 0 && r <= 5),
  };
}

const reader = await pipeline("question-answering", READER_MODEL, { dtype: "q8" });
const normalize = (s) =>
  s.toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, "").replace(/\b(a|an|the)\b/g, " ")
    .split(/\s+/).filter(Boolean).join(" ");
const covered = (hits) => Math.max(...hits.map((h) => h.similarity)) >= MIN_SIMILARITY;
let exact = 0;
let declined = 0;
for (const [i, { question, answers }] of sample.slice(0, READER_QUESTIONS).entries()) {
  const hits = index.search(question, queryVectors[i]);
  if (!covered(hits)) {
    declined++;
    continue;
  }
  const { answer } = await readAnswer(reader, question, hits);
  if (answers.map(normalize).includes(normalize(answer))) exact++;
}
let offTopicDeclined = 0;
for (const question of OFF_TOPIC) {
  if (!covered(index.search(question, await embed(question)))) offTopicDeclined++;
}
report.answers = {
  questions: READER_QUESTIONS,
  exact_match: exact / READER_QUESTIONS,
  wrongly_declined: declined / READER_QUESTIONS,
  off_topic_questions: OFF_TOPIC.length,
  off_topic_declined: offTopicDeclined / OFF_TOPIC.length,
};
writeFileSync(new URL("../results/demo.json", import.meta.url), JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));

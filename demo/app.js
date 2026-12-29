const PDFJS = "https://cdn.jsdelivr.net/npm/pdfjs-dist@6.5.438/build/";
const EXAMPLES = [
  "Where did Nikola Tesla die?",
  "Who founded the Yuan dynasty?",
  "How much of the world's rainforest is the Amazon?",
  "Who discovered penicillin?",
];
const $ = (id) => document.getElementById(id);
const megabytes = (n) => (n / 1e6).toFixed(0);

const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
const pending = new Map();
let nextId = 0;
function call(action, input = {}) {
  return new Promise((resolve, reject) => {
    pending.set(++nextId, { resolve, reject });
    worker.postMessage({ id: nextId, action, ...input });
  });
}

let corpus = "library";
let mode = "hybrid";
let ownReady = false;
let busy = false;
let lastQuestion = "";

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") {
    if (data.name === "ingest") {
      $("file-status").textContent = `Reading passage ${data.loaded} of ${data.total}`;
    } else if (data.loaded < data.total) {
      status(`Downloading the ${data.name} model once: ${megabytes(data.loaded)} of ${megabytes(data.total)} MB`);
    } else {
      status(`Starting the ${data.name} model`);
    }
    return;
  }
  const { resolve, reject } = pending.get(data.id);
  pending.delete(data.id);
  if (data.type === "error") reject(new Error(data.message));
  else resolve(data.value);
};
worker.onerror = () => {
  const message = "The search code could not load. Check your connection and reload the page.";
  for (const { reject } of pending.values()) reject(new Error(message));
  pending.clear();
  status(message, true);
};

function update() {
  $("ask").disabled = busy || (corpus === "own" && !ownReady);
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showAnswer(title, detail) {
  $("answer").replaceChildren(element("strong", title), element("span", detail));
}

function describe({ vectorRank, bm25Rank }) {
  const part = (name, rank) => (rank ? `${name} #${rank}` : `${name} not in top 50`);
  return `${part("meaning", vectorRank)}, ${part("keywords", bm25Rank)}`;
}

function showPassages(hits, answer) {
  $("passages").replaceChildren(...hits.map((hit, i) => {
    const item = element("li");
    const head = element("div", "", "source");
    head.append(element("b", hit.source), element("span", describe(hit)));
    const body = element("p");
    if (answer?.passage === i) item.id = "cited";
    if (answer?.passage === i && answer.start >= 0) {
      const end = answer.start + answer.answer.length;
      body.append(hit.text.slice(0, answer.start), element("mark", answer.answer), hit.text.slice(end));
    } else {
      body.textContent = hit.text;
    }
    item.append(head, body);
    return item;
  }));
}

async function ask(question) {
  if (busy || !question) return;
  busy = true;
  update();
  lastQuestion = question;
  $("result").hidden = true;
  status("Searching");
  try {
    const { hits, ms, covered } = await call("search", { corpus, question, mode });
    $("result").hidden = false;
    showPassages(hits);
    const searched = `Searched in ${Math.max(1, Math.round(ms))} ms`;
    if (!hits.length || !covered) {
      showAnswer("Not covered in these documents", "The closest passages are below, but none is a good match.");
    } else {
      showAnswer("Reading the passages…", "");
      const answer = await call("answer", { question, hits });
      showAnswer(answer.answer, "From ");
      const link = element("a", hits[answer.passage].source);
      link.href = "#cited";
      $("answer").lastChild.append(link);
      showPassages(hits, answer);
    }
    status(searched);
  } catch (error) {
    if ($("answer").textContent.startsWith("Reading")) {
      showAnswer("No answer this time", "The passages below were found, but the answer model did not load.");
    }
    status(`${error.message}. Ask again to retry.`.replace("..", "."), true);
  } finally {
    busy = false;
    update();
  }
}

function useCorpus(next) {
  corpus = next;
  const own = next === "own";
  $("use-library").setAttribute("aria-pressed", String(!own));
  $("use-own").setAttribute("aria-pressed", String(own));
  $("own-panel").hidden = !own;
  $("examples").hidden = own;
  $("result").hidden = true;
  lastQuestion = "";
  $("lede").textContent = own
    ? "Search your own files and get an answer with the passage it came from."
    : "Search 48 Wikipedia articles and get an answer with the passage it came from.";
  update();
}

async function readFile(file) {
  if (!/\.pdf$/i.test(file.name)) return { name: file.name, text: await file.text() };
  const pdfjs = await import(`${PDFJS}pdf.min.mjs`);
  // A worker can't start from another origin, so wrap it in a local one.
  const wrapper = new Blob([`import "${PDFJS}pdf.worker.min.mjs";`], { type: "text/javascript" });
  pdfjs.GlobalWorkerOptions.workerSrc = URL.createObjectURL(wrapper);
  const pdf = await pdfjs.getDocument({ data: await file.arrayBuffer() }).promise;
  const pages = [];
  for (let i = 1; i <= pdf.numPages; i++) {
    const { items } = await (await pdf.getPage(i)).getTextContent();
    pages.push(items.map((t) => t.str + (t.hasEOL ? "\n" : "")).join(""));
  }
  return { name: file.name, text: pages.join("\n") };
}

$("files").addEventListener("change", async ({ target }) => {
  const files = [...target.files];
  if (!files.length || busy) return;
  busy = true;
  ownReady = false;
  $("result").hidden = true;
  update();
  $("file-status").textContent = "Opening";
  try {
    const { chunks } = await call("ingest", { files: await Promise.all(files.map(readFile)) });
    ownReady = true;
    $("file-status").textContent = `${files.map((f) => f.name).join(", ")}: ${chunks} passages ready`;
    status("");
  } catch (error) {
    $("file-status").textContent = error.message;
  } finally {
    busy = false;
    target.value = "";
    update();
  }
});

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask($("question").value.trim());
});
$("use-library").addEventListener("click", () => busy || useCorpus("library"));
$("use-own").addEventListener("click", () => busy || useCorpus("own"));
for (const button of document.querySelectorAll("[data-mode]")) {
  button.addEventListener("click", () => {
    if (busy) return;
    mode = button.dataset.mode;
    for (const b of document.querySelectorAll("[data-mode]")) {
      b.setAttribute("aria-pressed", String(b === button));
    }
    ask(lastQuestion);
  });
}
for (const question of EXAMPLES) {
  const button = element("button", question);
  button.type = "button";
  button.addEventListener("click", () => {
    if (busy) return;
    $("question").value = question;
    ask(question);
  });
  $("examples").append(button);
}

status("Loading");
call("warm").then(() => busy || status("Ready"), (error) => status(error.message, true));

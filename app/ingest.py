"""Document chunking, embedding, and vector-store ingestion."""

import importlib.util
import os
import zlib

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

EXTENSIONS = (".txt", ".md", ".pdf")
ADD_BATCH = 1000  # under Chroma's limit for one call


class TFEmbeddingFunction:
    """Zero-download fallback embedder (TF hashing over character n-grams).

    No model download required, so the project always runs offline. Lower
    quality than sentence-transformers, but fully functional and dependency-free.
    """

    def __init__(self, dim: int = 768, ngram: int = 3):
        import numpy as np

        self._np = np
        self.dim = dim
        self.ngram = ngram

    def name(self) -> str:
        return "tf-hashing-ngram"

    @property
    def is_legacy(self) -> bool:
        return False

    def _tokens(self, text: str) -> list[str]:
        words = "".join(c if c.isalnum() else " " for c in text.lower()).split()
        toks = []
        for w in words:
            toks.append(w)
            if len(w) >= self.ngram:
                toks.extend(w[i : i + self.ngram] for i in range(len(w) - self.ngram + 1))
        return toks

    def _embed(self, text: str):
        vec = self._np.zeros(self.dim, dtype="float32")
        for t in self._tokens(text):
            # crc32, not hash(): Python salts str hashes per process, so a store
            # written by one process would be unreadable by the next.
            vec[zlib.crc32(t.encode("utf-8")) % self.dim] += 1.0
        norm = self._np.linalg.norm(vec)
        return (vec / norm) if norm > 0 else vec

    def __call__(self, input):
        if isinstance(input, str):
            return self._embed(input).tolist()
        return [self._embed(t).tolist() for t in input]

    def embed_documents(self, input):
        if isinstance(input, str):
            return [self._embed(input).tolist()]
        return [self._embed(d).tolist() for d in input]

    def embed_query(self, input):
        if isinstance(input, str):
            return self._embed(input).tolist()
        return [self._embed(q).tolist() for q in input]


def get_embedding_function():
    """Pick the embedder named by ``EMBEDDER``.

    - ``auto`` (default): all-MiniLM-L6-v2, through sentence-transformers if that
      is installed and ONNX Runtime otherwise
    - ``onnx``: all-MiniLM-L6-v2 through ONNX Runtime, without torch
    - ``hash``: offline character n-gram hashing, no download
    """
    choice = os.getenv("EMBEDDER", "auto").lower()
    if choice == "hash":
        return TFEmbeddingFunction()
    if choice not in ("auto", "onnx"):
        raise ValueError(f"EMBEDDER must be auto, onnx or hash, not {choice!r}")
    if choice == "auto" and importlib.util.find_spec("sentence_transformers"):
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    return embedding_functions.ONNXMiniLM_L6_V2()


class Ingester:
    def __init__(self, store_path: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=store_path)
        self.embed_fn = get_embedding_function()
        self.collection = self.client.get_or_create_collection(
            "documents", embedding_function=self.embed_fn
        )

    def _read_file(self, path: str) -> str:
        if path.endswith(".pdf"):
            reader = PdfReader(path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def _chunk(self, text: str, size: int = 700, overlap: int = 120) -> list[str]:
        chunks, start = [], 0
        n = len(text)
        while start < n:
            end = min(start + size, n)
            window = text[start:end]
            if end < n:
                cut = max(window.rfind("."), window.rfind("\n"))
                if cut > size // 2:
                    end = start + cut + 1
            chunks.append(text[start:end].strip())
            if end >= n:
                break
            start = end - overlap
        return [c for c in chunks if len(c) > 40]

    def ingest_file(self, path: str, source_id: str) -> int:
        return self.ingest_text(self._read_file(path), source_id)

    def ingest_text(self, text: str, source_id: str) -> int:
        return self.ingest_texts({source_id: text})

    def ingest_texts(self, texts: dict[str, str]) -> int:
        """Index ``{source_id: text}``, replacing what each source held before."""
        if not texts:
            return 0
        ids, documents, metadatas = [], [], []
        for source_id, text in texts.items():
            for i, chunk in enumerate(self._chunk(text)):
                # The checksum makes edited text a new id, which tells the engine's
                # cached keyword index to rebuild.
                ids.append(f"{source_id}-{i}-{zlib.crc32(chunk.encode('utf-8')):08x}")
                documents.append(chunk)
                metadatas.append({"source": source_id, "chunk": i})
        # Remove the old chunks first, so re-ingesting an edited or shortened file
        # leaves nothing stale behind.
        sources = list(texts)
        for start in range(0, len(sources), ADD_BATCH):
            self.collection.delete(where={"source": {"$in": sources[start : start + ADD_BATCH]}})
        for start in range(0, len(ids), ADD_BATCH):
            part = slice(start, start + ADD_BATCH)
            self.collection.add(
                ids=ids[part], documents=documents[part], metadatas=metadatas[part]
            )
        return len(ids)

    def ingest_path(self, path: str) -> int:
        if os.path.isfile(path):
            return self.ingest_file(path, os.path.basename(path))
        texts = {}
        for root, _, files in os.walk(path):
            for name in sorted(files):
                if name.endswith(EXTENSIONS):
                    full = os.path.join(root, name)
                    texts[os.path.relpath(full, path)] = self._read_file(full)
        return self.ingest_texts(texts)

    def count(self) -> int:
        return self.collection.count()

    def stats(self) -> dict:
        return {"total_chunks": self.collection.count()}

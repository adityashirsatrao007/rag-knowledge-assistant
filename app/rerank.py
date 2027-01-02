"""Cross-encoder reranking on ONNX Runtime, without torch.

First-stage search scores the question and the passage separately. A cross-encoder
reads them together, which is slower but more accurate, so it only sees the best
few candidates.
"""

import os
from functools import lru_cache

MODEL_REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAX_TOKENS = 512
BATCH = 16


class CrossEncoder:
    """Scores (question, passage) pairs. Higher means more relevant."""

    def __init__(self):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def fetch(name):
            return hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION)

        self.tokenizer = Tokenizer.from_file(fetch("tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS, strategy="only_second")
        self.tokenizer.enable_padding()
        self.session = onnxruntime.InferenceSession(
            fetch("onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )

    def score(self, question: str, passages: list[str]) -> list[float]:
        import numpy as np

        # Batch passages of similar length, so short ones aren't padded to the longest.
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        scores = [0.0] * len(passages)
        for start in range(0, len(order), BATCH):
            batch = order[start : start + BATCH]
            encoded = self.tokenizer.encode_batch([(question, passages[i]) for i in batch])
            logits = self.session.run(
                None,
                {
                    "input_ids": np.array([e.ids for e in encoded], dtype="int64"),
                    "attention_mask": np.array([e.attention_mask for e in encoded], dtype="int64"),
                    "token_type_ids": np.array([e.type_ids for e in encoded], dtype="int64"),
                },
            )[0]
            for i, value in zip(batch, logits[:, 0], strict=True):
                scores[i] = float(value)
        return scores


@lru_cache(maxsize=1)
def _load() -> CrossEncoder:
    return CrossEncoder()


def get_reranker() -> CrossEncoder | None:
    """Return the reranker when ``RERANK`` turns it on (see the README)."""
    choice = os.getenv("RERANK", "off").lower()
    if choice not in ("on", "off"):
        raise ValueError(f"RERANK must be on or off, not {choice!r}")
    return _load() if choice == "on" else None

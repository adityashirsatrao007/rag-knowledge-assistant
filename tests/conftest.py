import pytest


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Tests never download a model or call an LLM."""
    monkeypatch.setenv("EMBEDDER", "hash")
    monkeypatch.setenv("RERANK", "off")
    for name in ("OPENAI_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)

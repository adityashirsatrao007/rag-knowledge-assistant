"""Answers and citations, with a stand-in for the LLM."""

from types import SimpleNamespace

import pytest

from app.answers import build_prompt, check_citations, is_refusal, split_sentences
from app.ingest import Ingester
from app.rag import RAGEngine


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Thirty days [1].", ("Thirty days [1].", [1])),
        ("Thirty days [2][1].", ("Thirty days [2] [1].", [2, 1])),
        ("Both say so [1, 3].", ("Both say so [1] [3].", [1, 3])),
        ("Made up [9]. Real [2].", ("Made up. Real [2].", [2])),
        ("Zero is not a passage [0].", ("Zero is not a passage.", [])),
        ("No citation.", ("No citation.", [])),
    ],
)
def test_only_retrieved_passages_can_be_cited(answer, expected):
    assert check_citations(answer, passage_count=3) == expected


def test_prompt_numbers_match_the_sources():
    prompt = build_prompt(
        "Why?", [{"source": "a.txt", "text": "A"}, {"source": "b.txt", "text": "B"}]
    )
    assert "[1] (a.txt)\nA" in prompt and "[2] (b.txt)\nB" in prompt


def test_refusals_and_sentences():
    assert is_refusal("Not covered in the documents")
    assert is_refusal("The answer is: Not covered in the documents.")
    assert not is_refusal("It is covered on page 2 [1].")
    assert split_sentences("# Title\n\nIt costs 2.5 euros.\nPay now. Thanks") == [
        "It costs 2.5 euros.",
        "Pay now.",
        "Thanks",
    ]


@pytest.fixture()
def engine(tmp_path):
    Ingester(str(tmp_path)).ingest_texts(
        {
            "refunds.txt": "The refund window is thirty days from the day of delivery.",
            "hours.txt": "Support is open on weekdays from nine in the morning until five.",
        }
    )
    return RAGEngine(str(tmp_path), llm_base_url="http://localhost:1/v1", llm_model="stub")


def reply_with(engine, monkeypatch, reply):
    def create(**request):
        if isinstance(reply, Exception):
            raise reply
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(engine.llm.chat.completions, "create", create)
    return engine.answer("How long is the refund window?")


def test_a_local_llm_needs_no_key_and_its_citation_is_resolved(engine, monkeypatch):
    result = reply_with(engine, monkeypatch, "Thirty days [1].")
    assert (result["provider"], result["status"]) == ("stub", "answered")
    assert result["citations"] == [{"number": 1, "source": result["sources"][0]["source"]}]


def test_an_answer_without_a_real_citation_is_flagged(engine, monkeypatch):
    result = reply_with(engine, monkeypatch, "Ninety days [7].")
    assert (result["answer"], result["status"]) == ("Ninety days.", "uncited")


def test_llm_refusal_has_no_citations(engine, monkeypatch):
    result = reply_with(engine, monkeypatch, "Not covered in the documents. [1]")
    assert result["answer"] == "Not covered in the documents."
    assert (result["status"], result["citations"]) == ("not_covered", [])


@pytest.mark.parametrize("reply", [RuntimeError("down"), "[1]", "", None])
def test_useless_llm_replies_fall_back_to_a_quote(engine, monkeypatch, reply):
    result = reply_with(engine, monkeypatch, reply)
    assert result["provider"] == "extractive-fallback"
    assert "thirty days" in result["answer"]

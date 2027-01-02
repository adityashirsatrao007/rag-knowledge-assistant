"""The HTTP API, end to end on the offline embedder."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "refunds.txt").write_text(
        "Orders ship within two working days of payment. "
        "The refund window is thirty days from delivery."
    )
    (tmp_path / "secret.txt").write_text("The launch code is swordfish, and nobody may read it.")
    return folder


@pytest.fixture()
def client(tmp_path, data_dir, monkeypatch):
    monkeypatch.setenv("STORE_PATH", str(tmp_path / "store"))
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    with TestClient(app) as client:
        yield client


def ask(client, query, **body):
    return client.post("/ask", json={"query": query, **body})


def test_first_start_answers_from_the_data_folder_with_a_citation(client):
    body = ask(client, "What is the refund window?").json()
    assert body["status"] == "answered"
    assert body["answer"] == "The refund window is thirty days from delivery. [1]"
    assert body["citations"] == [{"number": 1, "source": "refunds.txt"}]


def test_question_the_documents_do_not_cover(client):
    body = ask(client, "Who painted the Mona Lisa?").json()
    assert body["status"] == "not_covered"
    assert body["citations"] == []


def test_ingest_inside_the_data_folder(client, data_dir):
    (data_dir / "hours.md").write_text("Support is open on weekdays from nine until five.")
    response = client.post("/ingest", params={"path": str(data_dir)})
    assert response.json() == {"chunks_ingested": 2, "total_chunks": 2}


def test_ingest_cannot_read_outside_the_data_folder(client, data_dir, tmp_path):
    (data_dir / "link").mkdir()
    (data_dir / "link" / "alias.txt").symlink_to(tmp_path / "secret.txt")
    for path in (
        tmp_path / "secret.txt",
        tmp_path / "missing.txt",  # same reply, so it can't be used to probe for files
        tmp_path,
        data_dir / ".." / "secret.txt",
        data_dir / "link" / "alias.txt",
        data_dir / "link",
    ):
        assert client.post("/ingest", params={"path": str(path)}).status_code == 403
    assert "swordfish" not in ask(client, "What is the launch code?").text


def test_ingest_reports_missing_and_unsupported_paths(client, data_dir):
    (data_dir / "settings.env").write_text("TOKEN=not-a-real-token-but-long-enough-to-index")
    assert client.post("/ingest", params={"path": str(data_dir / "nope")}).status_code == 404
    assert (
        client.post("/ingest", params={"path": str(data_dir / "settings.env")}).status_code == 400
    )


@pytest.mark.parametrize("body", [{"query": ""}, {"query": "a", "k": 0}, {"query": "a", "k": 21}])
def test_invalid_questions_are_rejected(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_internal_errors_stay_internal(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("secret connection string")

    monkeypatch.setattr(app.state.rag, "answer", broken)
    response = ask(client, "anything")
    assert response.status_code == 500
    assert "secret" not in response.text

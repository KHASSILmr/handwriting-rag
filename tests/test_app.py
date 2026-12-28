"""Tests for the chat API and source selection. They do not need Ollama or the database."""

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import app as web
import query_data


def make_results():
    return [
        (Document("[soil lab notes, page 1]\nBed B 5.2 44% low",
                  metadata={"source": "02_soil_lab_notes.pdf", "page": 1}), 0.21),
        (Document("[harvest report, page 1]\nTomatoes 42 kg",
                  metadata={"source": "05_harvest_report.pdf", "page": 1}), 0.48),
        (Document("[meeting minutes, page 2]\nNext meeting in May",
                  metadata={"source": "01_meeting_minutes.pdf", "page": 2}), 0.63),
    ]


client = TestClient(web.app)


def test_index_serves_the_chat_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "/api/chat" in response.text


def test_chat_returns_answer_and_sources(monkeypatch):
    fake = {
        "answer": "Bed B has a pH of 5.2 [Source 1].",
        "sources": [{"number": 1, "document": "02_soil_lab_notes.pdf", "page": 1,
                     "distance": 0.21, "text": "Bed B 5.2 44% low"}],
    }
    monkeypatch.setattr(query_data, "answer_question", lambda question: fake)

    response = client.post("/api/chat", json={"question": "What is the pH of bed B?"})

    assert response.status_code == 200
    assert response.json() == fake


def test_chat_rejects_empty_question():
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "   "}).status_code == 422


def test_chat_reports_ollama_down(monkeypatch):
    def down(question):
        raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setattr(query_data, "answer_question", down)
    response = client.post("/api/chat", json={"question": "anything"})
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_sources_keep_only_cited_passages_with_their_numbers():
    sources = query_data.select_sources("pH 5.2 [Source 1], 42 kg [Source 3]", make_results())
    assert [s["number"] for s in sources] == [1, 3]
    assert sources[0]["document"] == "02_soil_lab_notes.pdf"
    assert sources[0]["page"] == 1
    assert sources[0]["text"] == "Bed B 5.2 44% low"  # title line removed


def test_sources_show_everything_when_nothing_is_cited():
    sources = query_data.select_sources("Bed B has a pH of 5.2.", make_results())
    assert len(sources) == 3


def test_refusal_shows_no_sources():
    assert query_data.select_sources(query_data.REFUSAL, make_results()) == []
    assert query_data.select_sources("I don’t know.", make_results()) == []

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from eval.run import evaluate
from ragbot import app as web
from ragbot.answer import generate
from ragbot.bot import RagBot
from ragbot.chunking import Chunk, chunk_pages
from ragbot.ingest import Page, UnreadableDocument, read_document

SAMPLES = Path(__file__).parent.parent / "sample_docs"


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("RAGBOT_MODEL", raising=False)


@pytest.fixture
def bot():
    b = RagBot()
    for path in SAMPLES.glob("*.pdf"):
        b.add(path.name, path.read_bytes())
    return b


def test_chunks_keep_whole_sentences_and_overlap():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(10))
    chunks = chunk_pages([Page("a.txt", 1, text)], max_words=21)
    assert all(c.text.endswith(".") for c in chunks)
    assert chunks[1].text.startswith(chunks[0].text.split(". ")[-1][:20])
    assert all(f"number {i} " in " ".join(c.text for c in chunks) for i in range(10))


def test_a_sentence_longer_than_the_limit_is_kept():
    chunks = chunk_pages([Page("a.txt", 1, "word " * 50 + ". Next one here.")], max_words=10)
    assert " ".join(c.text for c in chunks).count("word") >= 50


def test_answer_has_the_right_page(bot):
    answer = bot.ask("How many hours should I fast before a blood test?")
    assert "8 hours" in answer.text
    assert (answer.citations[0].source, answer.citations[0].page) == ("lab-and-imaging.pdf", 1)


def test_unknown_question_is_refused(bot):
    answer = bot.ask("Do you have a swimming pool?")
    assert not answer.found and not answer.citations


@pytest.mark.parametrize("question", ["I have chest pain", "My father can't breathe"])
def test_urgent_questions_skip_the_documents(bot, question):
    assert bot.ask(question).mode == "safety"


def test_empty_bot_and_removal(bot):
    assert "upload" in RagBot().ask("Hello there?").text
    for name in list(bot.pages):
        bot.remove(name)
    assert bot.index is None


@pytest.mark.parametrize("name,data", [("a.exe", b"x"), ("a.pdf", b"not a pdf"), ("a.txt", b"  ")])
def test_unreadable_files_are_reported(name, data):
    with pytest.raises(UnreadableDocument):
        read_document(name, data)


def test_quality_does_not_drop():
    held_out = evaluate("holdout.jsonl")
    assert held_out["correct"] >= 11
    assert held_out["refused"] == held_out["unknown"]


def reply(monkeypatch, content, status=200):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("RAGBOT_MODEL", "test")
    body = {"choices": [{"message": {"content": content}}]}
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(status, json=body)))
    return generate("When?", [(Chunk(0, "a.txt", 1, "Open at 8."), 0.9)], client)


def test_model_answers_need_a_valid_source(monkeypatch):
    assert reply(monkeypatch, "At 8 [1].").citations[0].source == "a.txt"
    assert reply(monkeypatch, "At 8.") is None
    assert reply(monkeypatch, "At 8 [7].") is None
    assert reply(monkeypatch, "At 8 [1].", status=500) is None
    assert not reply(monkeypatch, "NOT_FOUND").found


def test_web_flow(monkeypatch):
    monkeypatch.setattr(web, "bot", RagBot())
    client = TestClient(web.app)
    assert client.get("/").status_code == 200
    assert client.post("/api/documents", files={"file": ("x.pdf", b"broken")}).status_code == 422
    assert client.post("/api/samples").json() == {"added": 3}
    assert client.post("/api/ask", json={"question": "Is there a payment plan?"}).json()["found"]
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.delete("/api/documents/patient-guide.pdf").status_code == 204
    assert client.delete("/api/documents/patient-guide.pdf").status_code == 404

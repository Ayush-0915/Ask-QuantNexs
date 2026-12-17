from types import SimpleNamespace

from src import llm
from src.prompt_templates import is_refusal
from src.rag_pipeline import cited_numbers
from src.retriever import search_query


def test_cited_numbers_single():
    assert cited_numbers("The answer. [2]") == [2]


def test_cited_numbers_grouped():
    assert cited_numbers("A [1, 2, 3, 4] B [2] C [1,5]") == [1, 2, 3, 4, 5]


def test_cited_numbers_none_and_empty_brackets():
    assert cited_numbers("No citations here.") == []
    assert cited_numbers("text [ ] more") == []


def test_search_query_drops_company_name():
    assert "quantnex" not in search_query("What is the office phone number of QuantNexs?").lower()


def test_search_query_keeps_question_when_nothing_else_left():
    assert "quantnex" in search_query("QuantNexs?").lower()


def test_is_refusal():
    assert is_refusal("The context does not say how many employees there are.")
    assert not is_refusal("The office phone number is 04448287298. [1]")


def test_llm_selects_ollama_when_no_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(llm, "_setting", lambda name, default="": default)
    assert not llm.is_online()
    assert llm.label() == "gemma2:9b (Ollama)"

    captured = {}

    def fake_post(url, json=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["json"] = json
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"message": {"content": "OK"}},
        )

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate("Say OK") == "OK"
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["model"] == "gemma2:9b"


def test_llm_selects_groq_when_api_key_set(monkeypatch):
    values = {"GROQ_API_KEY": "gsk_test_key", "GROQ_MODEL": "openai/gpt-oss-20b"}
    monkeypatch.setattr(llm, "_setting", lambda name, default="": values.get(name, default))
    assert llm.is_online()
    assert llm.label() == "openai/gpt-oss-20b (Groq)"

    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": "Groq OK"}}]},
        )

    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate("Say OK") == "Groq OK"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer gsk_test_key"
    assert captured["json"]["model"] == "openai/gpt-oss-20b"
    assert captured["json"]["reasoning_effort"] == "low"

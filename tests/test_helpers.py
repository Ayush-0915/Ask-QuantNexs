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

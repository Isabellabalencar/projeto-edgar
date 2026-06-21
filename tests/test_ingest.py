"""Unit tests for helpers that don't require API credentials."""

from types import SimpleNamespace

from app.utils import clean_documents, friendly_error, normalize_topic


def _doc(text: str):
    return SimpleNamespace(page_content=text, metadata={})


def test_clean_collapses_whitespace():
    doc = _doc("As   abelhas\n\nproduzem\t\tmel.")
    clean_documents([doc])
    assert doc.page_content == "As abelhas produzem mel."


def test_clean_strips_surrounding_whitespace():
    doc = _doc("   manejo do apiário   ")
    clean_documents([doc])
    assert doc.page_content == "manejo do apiário"


def test_clean_handles_empty_string():
    doc = _doc("    ")
    clean_documents([doc])
    assert doc.page_content == ""


def test_normalize_topic_lowercases_and_strips_punctuation():
    assert normalize_topic(" Produção de Mel! ") == "produção de mel"


def test_normalize_topic_collapses_spaces():
    assert normalize_topic("manejo    do   apiário") == "manejo do apiário"


def test_friendly_error_quota():
    exc = Exception("Error code: 429 - insufficient_quota: exceeded your current quota")
    assert "quota" in friendly_error(exc).lower()


def test_friendly_error_invalid_key():
    msg = friendly_error(Exception("Error code: 401 invalid_api_key"))
    assert "OPENAI_API_KEY" in msg


def test_friendly_error_generic():
    assert friendly_error(Exception("boom")) == "❌ Erro: boom"

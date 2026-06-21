"""Small text helpers shared across the ingestion and query pipelines."""

import re


def clean_documents(documents) -> None:
    """
    Normalise whitespace and strip trailing page numbers, in place.

    Works for any LangChain ``Document``-like object that exposes a mutable
    ``page_content`` attribute (PDF pages, YouTube transcripts, ...).
    """
    for doc in documents:
        # Collapse multiple spaces, line breaks and tabs
        doc.page_content = re.sub(r"\s+", " ", doc.page_content)
        # Remove isolated numbers at the end of pages
        doc.page_content = re.sub(r"(?<=\.)\s*\d+\s*$", "", doc.page_content)
        # Trim leading/trailing whitespace
        doc.page_content = doc.page_content.strip()


def friendly_error(exc) -> str:
    """Turn a raw exception into a short, user-friendly Portuguese message."""
    msg = str(exc)
    low = msg.lower()
    if "insufficient_quota" in low or "exceeded your current quota" in low:
        return (
            "⚠️ Sem créditos disponíveis na API OpenAI (quota excedida). "
            "Verifique o plano/faturação em platform.openai.com ou atualize a "
            "OPENAI_API_KEY no ficheiro .env e reinicie a app."
        )
    if "rate limit" in low or "ratelimit" in low or "code: 429" in low:
        return "⚠️ Limite de pedidos atingido. Aguarde alguns segundos e tente novamente."
    if "invalid_api_key" in low or "incorrect api key" in low or "error code: 401" in low:
        return "⚠️ Chave da API OpenAI inválida. Verifique a OPENAI_API_KEY no .env."
    return f"❌ Erro: {msg}"


def normalize_topic(topic: str) -> str:
    """
    Normalise a topic string detected by the LLM.

    Example: ' Produção de Mel! ' -> 'produção de mel'
    """
    topic = topic.strip().lower()
    # Keep letters (incl. accented), digits, spaces, underscores and hyphens
    topic = re.sub(r"[^a-zA-ZÀ-ÿ0-9\s_-]", "", topic)
    topic = re.sub(r"\s+", " ", topic)
    return topic[:80].strip()

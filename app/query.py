"""
Query / inference pipeline for the RAG Apicultura project.

Given a user question it:
    1. formats the conversation history (optional multi-turn memory)
    2. builds a Chroma metadata filter (access level, source, topic, video)
    3. retrieves the most relevant chunks
    4. generates a grounded answer with the chat model
"""

from langchain_core.output_parsers import StrOutputParser

from app import config
from app.prompts import (
    ANSWER_WITH_HISTORY_PROMPT,
    QUESTION_CLASSIFICATION_PROMPT,
)


def format_chat_history(history: list | None, max_turns: int = 5) -> str:
    """
    Convert a Gradio-style message history into a readable string.

    Each turn is usually a (user, assistant) pair, so we keep the last
    ``max_turns * 2`` messages.
    """
    if not history:
        return "No previous conversation."

    recent = history[-(max_turns * 2):]
    formatted = []
    for message in recent:
        role = message["role"].capitalize()
        formatted.append(f"{role}: {message['content']}")
    return "\n".join(formatted)


def build_metadata_filter(
    access_level: str = "public",
    source_type: str | None = None,
    topic: str | None = None,
    video_id: str | None = None,
) -> dict | None:
    """
    Build a Chroma ``where`` filter from optional constraints.

    Access rules:
        - premium users see "premium" and "public" content
        - everyone else sees only "public" content
    """
    filters: list[dict] = []

    if source_type:
        filters.append({"source_type": {"$eq": source_type}})
    if topic:
        filters.append({"topic": {"$eq": topic}})
    if video_id:
        filters.append({"video_id": {"$eq": video_id}})

    if access_level == "premium":
        filters.append({"access_level": {"$in": ["premium", "public"]}})
    else:
        filters.append({"access_level": {"$eq": "public"}})

    if not filters:
        return None
    if len(filters) == 1:
        return filters[0]
    return {"$and": filters}


def classify_question(question: str, topics: list[str]) -> str:
    """Classify a question into one of the known topics (or 'geral')."""
    chain = (
        QUESTION_CLASSIFICATION_PROMPT
        | config.get_classification_model()
        | StrOutputParser()
    )
    return chain.invoke(
        {"question": question, "topics": ", ".join(topics)}
    ).strip().lower()


def inference(
    question: str,
    *,
    access_level: str = "public",
    source_type: str | None = None,
    topic: str | None = None,
    video_id: str | None = None,
    chat_history: list | None = None,
    k: int | None = None,
) -> str:
    """
    Answer a question using retrieval-augmented generation with optional memory.

    Args:
        question: The user's question.
        access_level: "public" or "premium" — controls which content is visible.
        source_type: Restrict to "pdf" or "youtube".
        topic: Restrict to a specific topic.
        video_id: Restrict to a specific YouTube video.
        chat_history: Prior messages (Gradio "messages" format) for context.
        k: Number of chunks to retrieve (defaults to config.RETRIEVER_K).

    Returns:
        A grounded answer string.
    """
    vectorstore = config.get_vectorstore()
    k = k or config.RETRIEVER_K

    chroma_filter = build_metadata_filter(
        access_level=access_level,
        source_type=source_type,
        topic=topic,
        video_id=video_id,
    )

    search_kwargs = {"k": k}
    if chroma_filter:
        search_kwargs["filter"] = chroma_filter

    results = vectorstore.similarity_search(question, **search_kwargs)
    if not results:
        return "Não encontrei essa informação nos documentos disponíveis."

    context = "\n\n".join(
        f"[Fonte: {doc.metadata.get('source_type', 'desconhecida')} | "
        f"tópico: {doc.metadata.get('topic', 'desconhecido')}]\n{doc.page_content}"
        for doc in results
    )

    chain = ANSWER_WITH_HISTORY_PROMPT | config.get_chat_model() | StrOutputParser()
    return chain.invoke(
        {
            "context": context,
            "question": question,
            "history": format_chat_history(chat_history),
        }
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('Usage: python -m app.query "<your question>"')
        raise SystemExit(1)

    print(inference(sys.argv[1]))

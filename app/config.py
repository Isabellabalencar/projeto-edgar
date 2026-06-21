"""
Central configuration for the RAG Apicultura project.

All credentials are read from environment variables (loaded from a .env file).
Never hard-code API keys here — fill them in the .env file instead.
"""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PUBLIC_DIR = BASE_DIR / "data" / "public"
DATA_PREMIUM_DIR = BASE_DIR / "data" / "premium"
CHROMA_LOCAL_DIR = BASE_DIR / "storage" / "chroma_db"

# Load environment variables from .env (located at the project root)
load_dotenv(BASE_DIR / ".env")

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
CLASSIFICATION_MODEL = os.getenv("CLASSIFICATION_MODEL", "gpt-3.5-turbo")

# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "3"))

# --------------------------------------------------------------------------- #
# YouTube ingestion
# --------------------------------------------------------------------------- #
# Preferred transcript languages, tried in order.
YOUTUBE_LANGUAGES = [
    lang.strip()
    for lang in os.getenv("YOUTUBE_LANGUAGES", "pt,pt-PT,pt-BR,en").split(",")
    if lang.strip()
]

# --------------------------------------------------------------------------- #
# Vector store
# --------------------------------------------------------------------------- #
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "apicultura")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE", "apicultura")
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT")

# Use Chroma Cloud when both the API key and tenant are provided,
# otherwise fall back to a local persistent store under storage/chroma_db.
USE_CHROMA_CLOUD = bool(CHROMA_API_KEY and CHROMA_TENANT)


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """Return the configured embeddings model (cached)."""
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_chat_model() -> ChatOpenAI:
    """Return the main chat model used to generate answers (cached)."""
    return ChatOpenAI(model=CHAT_MODEL, temperature=0)


@lru_cache(maxsize=1)
def get_classification_model() -> ChatOpenAI:
    """Return the lightweight model used for topic/question classification (cached)."""
    return ChatOpenAI(model=CLASSIFICATION_MODEL, temperature=0)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """
    Return the Chroma vector store.

    Uses Chroma Cloud if CHROMA_API_KEY and CHROMA_TENANT are set,
    otherwise persists locally to storage/chroma_db.
    """
    embeddings = get_embeddings()

    if USE_CHROMA_CLOUD:
        return Chroma(
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
            chroma_cloud_api_key=CHROMA_API_KEY,
            tenant=CHROMA_TENANT,
            database=CHROMA_DATABASE,
        )

    CHROMA_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_LOCAL_DIR),
    )

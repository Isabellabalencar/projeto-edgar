"""
Ingestion pipelines for the RAG Apicultura project.

Two sources are supported:
    * PDF documents (local path or URL)        -> ingest_documents()
    * YouTube video transcripts (URL or ID)    -> ingest_youtube_video()

Both share the same core steps: auto-detect topic, clean, chunk, enrich
metadata, embed and store in Chroma.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser

from app import config
from app.prompts import TOPIC_DETECTION_PROMPT, VIDEO_TOPIC_DETECTION_PROMPT
from app.utils import clean_documents, friendly_error, normalize_topic
from app.youtube import (
    extract_video_id,
    fetch_youtube_transcript,
    transcript_to_documents,
)


def _split(documents):
    """Chunk documents using the project-wide splitter settings."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def _detect_topic(documents, prompt) -> str:
    """Detect the main topic from a sample of the documents."""
    chain = prompt | config.get_classification_model() | StrOutputParser()
    sample = ""
    for doc in documents[:3]:
        sample += doc.page_content + "\n\n"
    detected = chain.invoke({"content": sample[:4000]})
    return normalize_topic(detected)


# --------------------------------------------------------------------------- #
# PDF ingestion
# --------------------------------------------------------------------------- #
def ingest_documents(document_path: str, access_level: str = "public") -> tuple[int, str]:
    """
    Ingest a single PDF document (local path or URL) into the vector store.

    Returns:
        Tuple of (number of chunks stored, detected topic).
    """
    print("-" * 80)
    print("STARTING PDF INGESTION PIPELINE")
    print("-" * 80)

    vectorstore = config.get_vectorstore()
    doc_id = os.path.basename(document_path)

    print("\n[1/6] Loading file...")
    documents = PyPDFLoader(document_path).load()
    print(f"✓ Loaded {len(documents)} pages from file")

    print("\n[2/6] Auto-detecting document topic...")
    detected_topic = _detect_topic(documents, TOPIC_DETECTION_PROMPT)
    print(f"✓ Topic auto-detected: '{detected_topic}'")

    print("\n[3/6] Applying text preprocessing...")
    clean_documents(documents)
    print(f"✓ Cleaned {len(documents)} pages")

    print("\n[4/6] Chunking documents...")
    chunks = _split(documents)
    print(f"✓ Split into {len(chunks)} chunks")

    print("\n[5/6] Enriching chunks with metadata...")
    for i, chunk in enumerate(chunks):
        chunk.metadata.update(
            {
                "source_type": "pdf",
                "doc_id": doc_id,
                "topic": detected_topic,
                "access_level": access_level,
                "chunk_index": i,
            }
        )
    print("✓ Metadata enriched for all chunks")
    if chunks:
        print(f"  Example: {chunks[0].metadata}")

    print("\n[6/6] Creating embeddings and storing in Chroma...")
    # Delete any previous chunks of this file so a re-run is an upsert,
    # then store with deterministic ids (idempotent across app restarts).
    try:
        vectorstore._collection.delete(where={"doc_id": doc_id})
    except Exception as exc:  # noqa: BLE001
        print(f"⚠ Could not delete old chunks for {doc_id}: {exc}")
    ids = [f"pdf_{access_level}_{doc_id}_chunk_{i}" for i in range(len(chunks))]
    vectorstore.add_documents(documents=chunks, ids=ids)
    print("✓ Embeddings created and stored")

    return len(chunks), detected_topic


# --------------------------------------------------------------------------- #
# YouTube ingestion
# --------------------------------------------------------------------------- #
def ingest_youtube_video(
    youtube_url_or_id: str,
    access_level: str = "public",
    reset: bool = True,
) -> tuple[int, str, str]:
    """
    Ingest a YouTube video's transcript into the vector store.

    Args:
        youtube_url_or_id: YouTube URL or raw 11-char video ID.
        access_level: Access level tag stored in metadata.
        reset: If True, delete previously ingested chunks for this video first
            (makes re-ingestion idempotent).

    Returns:
        Tuple of (number of chunks stored, detected topic, video_id).
    """
    print("-" * 80)
    print("STARTING YOUTUBE INGESTION PIPELINE")
    print("-" * 80)

    vectorstore = config.get_vectorstore()

    print("\n[1/7] Extracting YouTube video ID...")
    video_id = extract_video_id(youtube_url_or_id)
    print(f"✓ Video ID extracted: {video_id}")

    print("\n[2/7] Resetting old chunks from this video...")
    if reset:
        try:
            # Use the underlying Chroma collection: the LangChain wrapper's
            # delete() only accepts ids=, not a where= filter.
            vectorstore._collection.delete(where={"video_id": video_id})
            print(f"✓ Old chunks removed for video: {video_id}")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠ Could not delete old chunks automatically: {exc}")
            print("Continuing ingestion...")
    else:
        print("✓ Reset skipped")

    print("\n[3/7] Fetching YouTube transcript...")
    transcript_data = fetch_youtube_transcript(video_id)
    print(f"✓ Transcript fetched with {len(transcript_data)} snippets")

    print("\n[4/7] Converting transcript to LangChain Document...")
    documents = transcript_to_documents(transcript_data, video_id)
    print(f"✓ Document size: {len(documents[0].page_content)} characters")

    print("\n[5/7] Auto-detecting video topic...")
    detected_topic = _detect_topic(documents, VIDEO_TOPIC_DETECTION_PROMPT)
    print(f"✓ Topic auto-detected: '{detected_topic}'")

    print("\n[6/7] Cleaning and chunking...")
    clean_documents(documents)
    chunks = _split(documents)
    if not chunks:
        raise ValueError("Nenhum chunk foi gerado a partir da transcrição.")
    print(f"✓ Split into {len(chunks)} chunks")

    print("\n[7/7] Enriching metadata and storing in Chroma...")
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    for i, chunk in enumerate(chunks):
        chunk.metadata.update(
            {
                "source_type": "youtube",
                "video_id": video_id,
                "video_url": video_url,
                "topic": detected_topic,
                "access_level": access_level,
                "chunk_index": i,
            }
        )
    # Deterministic ids make re-ingestion an upsert instead of a duplicate.
    ids = [f"youtube_{video_id}_chunk_{i}" for i in range(len(chunks))]
    vectorstore.add_documents(documents=chunks, ids=ids)
    print("✓ Embeddings created and stored")
    if chunks:
        print(f"  Example: {chunks[0].metadata}")

    return len(chunks), detected_topic, video_id


# --------------------------------------------------------------------------- #
# Folder ingestion (startup library)
# --------------------------------------------------------------------------- #
def ingest_folder(directory, access_level: str) -> list[dict]:
    """
    Ingest every PDF found directly inside ``directory`` at the given access level.

    Returns a list of per-file result dicts: {name, chunks, topic}.
    Missing folders and non-PDF files are ignored.
    """
    directory = Path(directory)
    results: list[dict] = []
    if not directory.exists():
        return results

    for pdf in sorted(directory.glob("*.pdf")):
        try:
            chunks, topic = ingest_documents(str(pdf), access_level)
            results.append({"name": pdf.name, "chunks": chunks, "topic": topic})
        except Exception as exc:  # noqa: BLE001
            print(f"⚠ Failed to ingest {pdf.name}: {exc}")
            results.append(
                {"name": pdf.name, "chunks": 0, "topic": friendly_error(exc)}
            )
    return results


def ingest_default_folders() -> dict[str, list[dict]]:
    """
    Ingest the default library at startup:
        data/public   -> access_level "public"
        data/premium  -> access_level "premium"

    Returns {"public": [...], "premium": [...]}.
    """
    print("=" * 80)
    print("INGESTING DEFAULT LIBRARY (data/public=public, data/premium=premium)")
    print("=" * 80)
    return {
        "public": ingest_folder(config.DATA_PUBLIC_DIR, "public"),
        "premium": ingest_folder(config.DATA_PREMIUM_DIR, "premium"),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage:\n"
            "  python -m app.ingest folders                       # data/public + data/premium\n"
            "  python -m app.ingest pdf <path_or_url> [access_level]\n"
            "  python -m app.ingest youtube <url_or_id> [access_level]"
        )
        raise SystemExit(1)

    kind = sys.argv[1]
    target = sys.argv[2] if len(sys.argv) > 2 else None
    level = sys.argv[3] if len(sys.argv) > 3 else "public"

    if kind == "folders":
        summary = ingest_default_folders()
        print("\nLibrary summary:", summary)
    elif kind == "pdf" and target:
        ingest_documents(target, level)
    elif kind == "youtube" and target:
        ingest_youtube_video(target, level)
    else:
        # Backwards-compatible: treat a single arg as a PDF path/url.
        ingest_documents(kind, target or "public")

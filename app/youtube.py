"""
YouTube transcript loading helpers.

Turns a YouTube URL (or raw video ID) into LangChain ``Document`` objects by
fetching the video's transcript. Used as a second ingestion source alongside
PDFs.
"""

import re
from urllib.parse import urlparse, parse_qs

from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

from app import config


def extract_video_id(youtube_url_or_id: str) -> str:
    """
    Extract the 11-character video ID from a URL or raw ID.

    Accepts:
        - Raw ID: dQw4w9WgXcQ
        - Standard URL: https://www.youtube.com/watch?v=dQw4w9WgXcQ
        - Short URL: https://youtu.be/dQw4w9WgXcQ
        - Embed URL: https://www.youtube.com/embed/dQw4w9WgXcQ
    """
    text = youtube_url_or_id.strip()

    if re.fullmatch(r"[A-Za-z0-9_-]{11}", text):
        return text

    parsed = urlparse(text)

    if "youtube.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        if "v" in qs:
            return qs["v"][0]
        # /embed/<id> or /shorts/<id>
        match = re.search(r"/(?:embed|shorts)/([A-Za-z0-9_-]{11})", parsed.path)
        if match:
            return match.group(1)

    if "youtu.be" in parsed.netloc:
        video_id = parsed.path.strip("/")
        if video_id:
            return video_id

    raise ValueError("Não foi possível extrair o ID do vídeo do YouTube.")


def fetch_youtube_transcript(video_id: str):
    """
    Fetch a video's transcript, preferring the languages in config.YOUTUBE_LANGUAGES.
    """
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        transcript = transcript_list.find_transcript(config.YOUTUBE_LANGUAGES)
        return transcript.fetch()
    except NoTranscriptFound:
        raise ValueError("Não foi encontrada transcrição para este vídeo.")
    except TranscriptsDisabled:
        raise ValueError("As transcrições estão desativadas para este vídeo.")
    except VideoUnavailable:
        raise ValueError("O vídeo não está disponível.")
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        raise ValueError(f"Erro ao obter a transcrição: {exc}")


def transcript_to_documents(transcript_data, video_id: str) -> list[Document]:
    """
    Convert a fetched transcript into a single LangChain Document.

    The transcript snippets are joined into one text blob; chunking happens
    later in the ingestion pipeline.
    """
    parts = []
    for item in transcript_data:
        text = getattr(item, "text", None)
        if text is None and isinstance(item, dict):
            text = item.get("text", "")
        if text:
            parts.append(text.strip())

    full_text = "\n".join(parts).strip()
    if not full_text:
        raise ValueError("A transcrição veio vazia.")

    doc = Document(
        page_content=full_text,
        metadata={
            "source": f"https://www.youtube.com/watch?v={video_id}",
            "source_type": "youtube",
            "video_id": video_id,
            "video_url": f"https://www.youtube.com/watch?v={video_id}",
        },
    )
    return [doc]

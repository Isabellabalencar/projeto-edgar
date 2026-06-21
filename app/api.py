"""
FastAPI application exposing the RAG Apicultura pipeline over HTTP.

Run with:
    uvicorn app.api:app --reload

Endpoints:
    GET  /health           -> simple health check
    POST /ingest/pdf       -> ingest a PDF (path or URL)
    POST /ingest/youtube   -> ingest a YouTube video transcript
    POST /query            -> ask a question and get a grounded answer
"""

from fastapi import FastAPI
from pydantic import BaseModel

from app.ingest import ingest_documents, ingest_youtube_video
from app.query import inference

app = FastAPI(
    title="RAG Apicultura",
    description="Assistente de apicultura baseado em RAG (PDFs + vídeos do YouTube).",
    version="2.0.0",
)


class PdfIngestRequest(BaseModel):
    document_path: str
    access_level: str = "public"


class PdfIngestResponse(BaseModel):
    chunks: int
    topic: str


class YoutubeIngestRequest(BaseModel):
    url_or_id: str
    access_level: str = "public"
    reset: bool = True


class YoutubeIngestResponse(BaseModel):
    chunks: int
    topic: str
    video_id: str


class QueryRequest(BaseModel):
    question: str
    access_level: str = "public"
    source_type: str | None = None
    topic: str | None = None
    video_id: str | None = None
    chat_history: list[dict] | None = None
    k: int | None = None


class QueryResponse(BaseModel):
    answer: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest/pdf", response_model=PdfIngestResponse)
def ingest_pdf(request: PdfIngestRequest) -> PdfIngestResponse:
    chunks, topic = ingest_documents(request.document_path, request.access_level)
    return PdfIngestResponse(chunks=chunks, topic=topic)


@app.post("/ingest/youtube", response_model=YoutubeIngestResponse)
def ingest_youtube(request: YoutubeIngestRequest) -> YoutubeIngestResponse:
    chunks, topic, video_id = ingest_youtube_video(
        request.url_or_id, request.access_level, request.reset
    )
    return YoutubeIngestResponse(chunks=chunks, topic=topic, video_id=video_id)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    answer = inference(
        request.question,
        access_level=request.access_level,
        source_type=request.source_type,
        topic=request.topic,
        video_id=request.video_id,
        chat_history=request.chat_history,
        k=request.k,
    )
    return QueryResponse(answer=answer)

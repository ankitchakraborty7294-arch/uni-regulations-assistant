"""HTTP layer for the University Regulations Assistant.

Run from the folder that contains vectorstore/:
    uvicorn main:app            (if main.py is in that folder)
    uvicorn backend.main:app    (if main.py is in backend/)
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints

if __package__:  # Started as backend.main
    from . import rag
else:            # Started as main, from inside the backend folder
    import rag

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
)
for noisy in ("httpx", "google_genai"):  # Hide the SDK's per-request chatter.
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


# ---------------------------------------------------------------------------
# Request and response models (the contract with the frontend)
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]
    top_k: int = Field(default=4, ge=1, le=8)


class Source(BaseModel):
    source: str
    page: int | str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class HealthResponse(BaseModel):
    status: str
    message: str
    index_loaded: bool
    total_chunks: int


class DocumentsResponse(BaseModel):
    documents: list[str]


class UploadResponse(BaseModel):
    filename: str
    pages: int
    chunks_added: int
    total_chunks: int


def to_http_error(exc: rag.RAGError) -> HTTPException:
    """Turn a pipeline error into the matching HTTP response."""
    if isinstance(exc, rag.IndexNotReadyError):
        logger.error("%s", exc)  # File paths stay in the log, not in the response.
        return HTTPException(exc.status_code, "The document index is not loaded on the server.")
    headers = None
    if isinstance(exc, rag.RateLimitError):
        headers = {"Retry-After": str(exc.retry_after)}
    return HTTPException(exc.status_code, str(exc), headers=headers)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the index before serving, so the first question is not slowed down."""
    started = time.perf_counter()
    try:
        resources = rag.load_resources()
        logger.info(
            "Index ready: %d chunks, %d documents (%.0f ms)",
            resources.index.ntotal,
            len(rag.list_documents()),
            (time.perf_counter() - started) * 1000,
        )
    except rag.IndexNotReadyError as exc:
        logger.error("Starting without a search index. %s", exc)
    yield


app = FastAPI(title="University Regulations Assistant API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    """Send `detail` as a readable string, which the frontend can display."""
    detail = "; ".join(f"{err['loc'][-1]}: {err['msg']}" for err in exc.errors())
    return JSONResponse(status_code=422, content={"detail": detail})


# Endpoints are plain `def` on purpose: FastAPI runs them in a thread pool, so a
# blocking Gemini call does not stall other requests.

@app.get("/health", response_model=HealthResponse)
def health():
    total = rag.index_size()
    loaded = total is not None
    message = (
        "University Regulations Assistant API is running."
        if loaded
        else "API is running, but the document index is not loaded. See the server log."
    )
    return {"status": "ok", "message": message, "index_loaded": loaded, "total_chunks": total or 0}


@app.get("/documents", response_model=DocumentsResponse)
def documents():
    return {"documents": rag.list_documents()}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    started = time.perf_counter()
    status, cache_status, source_count = 200, "MISS", 0
    try:
        result = rag.ask_question(request.question, request.top_k)
        cache_status = "HIT" if result["cache_hit"] else "MISS"
        source_count = len(result["sources"])
        return result  # AskResponse drops the internal cache_hit field.
    except rag.RAGError as exc:
        status = exc.status_code
        raise to_http_error(exc) from exc
    except Exception as exc:
        status = 500
        logger.exception("Unexpected error in /ask")
        raise HTTPException(status, "Something went wrong while answering.") from exc
    finally:
        logger.info(
            "POST /ask | %d | %6.0f ms | cache=%-4s | sources=%d | top_k=%d | %r",
            status,
            (time.perf_counter() - started) * 1000,
            cache_status,
            source_count,
            request.top_k,
            request.question[:60],
        )
        
@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...)):
    started = time.perf_counter()
    status, chunks_added = 200, 0
    filename = file.filename or ""
    try:
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(400, "Please upload a PDF file.")

        file_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
        if not file_bytes:
            raise HTTPException(400, "The uploaded file is empty.")
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(400, "File is too large. Maximum size is 10 MB.")

        result = rag.add_pdf_to_index(file_bytes, filename)
        chunks_added = result["chunks_added"]
        return result
    except HTTPException as exc:
        status = exc.status_code
        raise
    except rag.RAGError as exc:
        status = exc.status_code
        raise to_http_error(exc) from exc
    except Exception as exc:
        status = 500
        logger.exception("Unexpected error in /upload")
        raise HTTPException(status, "Something went wrong while indexing the PDF.") from exc
    finally:
        logger.info(
            "POST /upload | %d | %6.0f ms | chunks=%d | %r",
            status,
            (time.perf_counter() - started) * 1000,
            chunks_added,
            filename[:60],
        )
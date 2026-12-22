import os
import hashlib
import asyncio
import json
import urllib.request
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SERVICE_ROLE = os.getenv("SERVICE_ROLE", "search").strip().lower()
STORE_API_URL = os.getenv("STORE_API_URL", "http://rag-ingestion:8000").rstrip("/")
PDF_DIR = Path(os.getenv("PDF_DIR", "/data/runbooks"))
CHROMA_HOST = os.getenv("CHROMA_HOST", "chroma")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "eks_runbooks")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
PDF_PARSER = os.getenv("PDF_PARSER", "pymupdf4llm").strip().lower()
RAG_FRAMEWORK = os.getenv("RAG_FRAMEWORK", "langchain-core").strip().lower()
VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma").strip().lower()

SYSTEM_PROMPT = (
    "Answer only from the supplied context. Keep answers concise and direct: "
    "usually 1 sentence or up to 2 short steps when a procedure is needed. "
    "Include only details needed to answer the question; avoid repetition, lengthy "
    "explanations, and unnecessary background. Preserve important technical details, "
    "commands, warnings, constraints, and inline source citations in the format "
    "[filename, page N]. If the context does not contain the answer, say so. "
    "Never invent commands, settings, or page references."
)

backend = None
indexed_chunks: list[Document] = []
indexed_files: dict[str, str] = {}
corpus_digest: str | None = None


def backend_config() -> dict[str, Any]:
    return {
        "service_role": SERVICE_ROLE,
        "embedding_model": EMBED_MODEL,
        "vector_store": VECTOR_STORE,
        "chroma_host": CHROMA_HOST,
        "qdrant_url": os.getenv("QDRANT_URL", "http://qdrant:6333"),
        "qdrant_collection": os.getenv("QDRANT_COLLECTION", COLLECTION),
        "embedding_dim": int(os.getenv("EMBEDDING_DIM", "384")),
        "chroma_port": CHROMA_PORT,
        "collection": COLLECTION,
        "groq_model": GROQ_MODEL,
        "system_prompt": SYSTEM_PROMPT,
    }


def create_backend():
    if RAG_FRAMEWORK == "langchain-core":
        from app.backends.langchain_backend import RAGBackend
    elif RAG_FRAMEWORK == "haystack":
        from app.backends.haystack_backend import RAGBackend
    else:
        raise ValueError(
            f"Unsupported RAG_FRAMEWORK={RAG_FRAMEWORK!r}; "
            "use 'langchain-core' or 'haystack'"
        )
    if VECTOR_STORE not in {"chroma", "qdrant"}:
        raise ValueError(f"Unsupported VECTOR_STORE={VECTOR_STORE!r}; use chroma or qdrant")
    return RAGBackend(backend_config())


def load_pdf_documents() -> list[Document]:
    """Extract PDF pages with the selected parser, preserving page-level metadata."""
    supported_parsers = {"pymupdf4llm", "docling", "pymupdf"}
    if PDF_PARSER not in supported_parsers:
        raise ValueError(
            f"Unsupported PDF_PARSER={PDF_PARSER!r}; use one of {sorted(supported_parsers)}"
        )

    docs: list[Document] = []
    header_margin = float(os.getenv("PDF_HEADER_MARGIN", "55"))
    footer_margin = float(os.getenv("PDF_FOOTER_MARGIN", "40"))

    pymupdf4llm = None
    docling_converter = None
    if PDF_PARSER == "pymupdf4llm":
        import pymupdf.layout  # noqa: F401
        import pymupdf4llm as pymupdf4llm_module
        pymupdf4llm = pymupdf4llm_module
    elif PDF_PARSER == "docling":
        from docling.document_converter import DocumentConverter
        docling_converter = DocumentConverter()

    if PDF_PARSER in {"pymupdf4llm", "pymupdf"}:
        import fitz

    for path in sorted(PDF_DIR.rglob("*.pdf")):
        try:
            if PDF_PARSER == "docling":
                result = docling_converter.convert(path)
                parsed_document = result.document
                for page_number in sorted(parsed_document.pages):
                    text = parsed_document.export_to_markdown(
                        page_no=page_number, image_mode="placeholder"
                    ).strip()
                    if text:
                        docs.append(Document(
                            page_content=text,
                            metadata={
                                "source_file": path.name,
                                "source_path": str(path),
                                "page": int(page_number) - 1,
                            },
                        ))
            elif PDF_PARSER == "pymupdf4llm":
                with fitz.open(path) as pdf:
                    page_chunks = pymupdf4llm.to_text(
                        pdf, header=False, footer=False, page_chunks=True
                    )
                    for page_index, page_chunk in enumerate(page_chunks):
                        text = page_chunk.get("text", "").strip()
                        if not text:
                            continue
                        page_metadata = page_chunk.get("metadata", {})
                        page_number = page_metadata.get(
                            "page_number", page_metadata.get("page", page_index + 1)
                        )
                        docs.append(Document(
                            page_content=text,
                            metadata={
                                "source_file": path.name,
                                "source_path": str(path),
                                "page": int(page_number) - 1,
                            },
                        ))
            else:
                with fitz.open(path) as pdf:
                    for page_number, page in enumerate(pdf):
                        rect = page.rect
                        content_rect = fitz.Rect(
                            rect.x0, rect.y0 + header_margin,
                            rect.x1, rect.y1 - footer_margin,
                        )
                        text = page.get_text(
                            "text", clip=content_rect, sort=True
                        ).strip()
                        if text:
                            docs.append(Document(
                                page_content=text,
                                metadata={
                                    "source_file": path.name,
                                    "source_path": str(path),
                                    "page": page_number,
                                },
                            ))
        except Exception as exc:
            print(f"Skipping {path} with parser={PDF_PARSER}: {exc}", flush=True)
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source_file", "unknown.pdf")
        page = chunk.metadata.get("page", 0)
        digest = hashlib.sha256(chunk.page_content.encode()).hexdigest()[:16]
        chunk.metadata["chunk_id"] = f"{source}:{page}:{i}:{digest}"
    return chunks


def index_runbooks() -> dict[str, Any]:
    if SERVICE_ROLE != "store":
        raise RuntimeError("Indexing is available only in the rag-store service")
    global indexed_chunks, indexed_files
    docs = load_pdf_documents()
    chunks = chunk_documents(docs)
    backend.index_documents(chunks)
    indexed_chunks = chunks
    indexed_files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in PDF_DIR.rglob("*.pdf")
    }
    return {
        "framework": RAG_FRAMEWORK,
        "vector_store": VECTOR_STORE,
        "files": len(indexed_files),
        "pages": len(docs),
        "chunks": len(chunks),
        "collection": COLLECTION,
    }


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    file: str
    page: int
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


async def periodic_indexing():
    while True:
        try:
            current = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in PDF_DIR.rglob("*.pdf")
            }
            if current != indexed_files:
                print("Runbook change detected; rebuilding the index", flush=True)
                index_runbooks()
        except Exception as exc:
            print(f"Periodic indexing failed: {exc}", flush=True)
        await asyncio.sleep(300)


def sync_corpus_from_store() -> None:
    global indexed_chunks, indexed_files, corpus_digest
    with urllib.request.urlopen(f"{STORE_API_URL}/internal/corpus", timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    chunks = payload.get("chunks", [])
    digest = hashlib.sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()
    if digest == corpus_digest:
        return
    backend.refresh_vectorstore()
    backend.load_corpus(chunks)
    indexed_chunks = [
        Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
        for item in chunks
    ]
    indexed_files = {
        doc.metadata.get("source_file", "unknown.pdf"): ""
        for doc in indexed_chunks
    }
    corpus_digest = digest


async def periodic_corpus_sync():
    while True:
        try:
            await asyncio.to_thread(sync_corpus_from_store)
        except Exception as exc:
            print(f"Store corpus sync failed: {exc}", flush=True)
        await asyncio.sleep(60)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global backend
    if SERVICE_ROLE not in {"store", "search"}:
        raise ValueError("SERVICE_ROLE must be 'store' or 'search'")
    backend = create_backend()
    if SERVICE_ROLE == "store":
        for _ in range(60):
            if any(PDF_DIR.rglob("*.pdf")):
                break
            await asyncio.sleep(2)
        try:
            index_runbooks()
        except Exception as exc:
            print(f"Initial indexing deferred: {exc}", flush=True)
        task = asyncio.create_task(periodic_indexing())
    else:
        try:
            await asyncio.to_thread(sync_corpus_from_store)
        except Exception as exc:
            print(f"Initial corpus sync deferred: {exc}", flush=True)
        task = asyncio.create_task(periodic_corpus_sync())
    yield
    task.cancel()


app = FastAPI(title=f"Runbook RAG {SERVICE_ROLE.title()} Service", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    if SERVICE_ROLE == "search" and not indexed_chunks:
        raise HTTPException(status_code=503, detail="Search corpus is not synchronized yet")
    return {
        "status": "ok",
        "service": SERVICE_ROLE,
        "framework": RAG_FRAMEWORK,
        "vector_store": VECTOR_STORE,
        "pdf_dir": str(PDF_DIR),
        "indexed_chunks": len(indexed_chunks),
    }


@app.get("/internal/corpus")
def corpus():
    if SERVICE_ROLE != "store":
        raise HTTPException(status_code=404, detail="Not found")
    return {
        "chunks": [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in indexed_chunks
        ]
    }


@app.post("/index")
def index():
    if SERVICE_ROLE != "store":
        raise HTTPException(status_code=404, detail="Not found")
    try:
        return index_runbooks()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if SERVICE_ROLE != "search":
        raise HTTPException(status_code=404, detail="Not found")
    if backend is None:
        raise HTTPException(status_code=503, detail="RAG backend is not ready")
    try:
        top_k = request.top_k or TOP_K
        retrieved = backend.retrieve(request.question, top_k)
        if not retrieved:
            raise HTTPException(status_code=404, detail="No matching runbook content found")
        answer = backend.generate_answer(request.question, retrieved)
        sources = []
        seen = set()
        for doc in retrieved:
            metadata = doc.metadata if hasattr(doc, "metadata") else doc.meta
            content = doc.page_content if hasattr(doc, "page_content") else doc.content
            key = (metadata.get("source_file"), int(metadata.get("page", 0)))
            if key not in seen:
                seen.add(key)
                sources.append(Source(
                    file=key[0] or "unknown.pdf",
                    page=key[1] + 1,
                    excerpt=content[:500],
                ))
        return AskResponse(answer=answer, sources=sources)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/documents")
def documents():
    return {
        "pdf_directory": str(PDF_DIR),
        "files": sorted(indexed_files),
        "indexed_chunks": len(indexed_chunks),
    }

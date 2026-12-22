import asyncio
import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.backend_factory import create_backend
from common.config import get_framework, get_vector_store

PDF_DIR = Path(os.getenv("PDF_DIR", "/data/runbooks"))
PDF_PARSER = os.getenv("PDF_PARSER", "pymupdf4llm").strip().lower()
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "eks_runbooks")

backend = None
indexed_chunks: list[Document] = []
indexed_files: dict[str, str] = {}

def load_pdf_documents() -> list[Document]:
    """Extract PDF pages with the selected parser and preserve page metadata."""
    supported = {"pymupdf4llm", "docling", "pymupdf"}
    if PDF_PARSER not in supported:
        raise ValueError(f"Unsupported PDF_PARSER={PDF_PARSER!r}; use one of {sorted(supported)}")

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
                parsed = docling_converter.convert(path).document
                for page_number in sorted(parsed.pages):
                    text = parsed.export_to_markdown(page_no=page_number, image_mode="placeholder").strip()
                    if text:
                        docs.append(Document(page_content=text, metadata={
                            "source_file": path.name, "source_path": str(path), "page": int(page_number) - 1
                        }))
            elif PDF_PARSER == "pymupdf4llm":
                with fitz.open(path) as pdf:
                    pages = pymupdf4llm.to_text(pdf, header=False, footer=False, page_chunks=True)
                    for page_index, page_chunk in enumerate(pages):
                        text = page_chunk.get("text", "").strip()
                        if text:
                            metadata = page_chunk.get("metadata", {})
                            page_number = metadata.get("page_number", metadata.get("page", page_index + 1))
                            docs.append(Document(page_content=text, metadata={
                                "source_file": path.name, "source_path": str(path), "page": int(page_number) - 1
                            }))
            else:
                with fitz.open(path) as pdf:
                    for page_number, page in enumerate(pdf):
                        rect = page.rect
                        clip = fitz.Rect(rect.x0, rect.y0 + header_margin, rect.x1, rect.y1 - footer_margin)
                        text = page.get_text("text", clip=clip, sort=True).strip()
                        if text:
                            docs.append(Document(page_content=text, metadata={
                                "source_file": path.name, "source_path": str(path), "page": page_number
                            }))
        except Exception as exc:
            print(f"Skipping {path} with parser={PDF_PARSER}: {exc}", flush=True)
    return docs

def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for index, chunk in enumerate(chunks):
        source = chunk.metadata.get("source_file", "unknown.pdf")
        page = chunk.metadata.get("page", 0)
        digest = hashlib.sha256(chunk.page_content.encode()).hexdigest()[:16]
        chunk.metadata["chunk_id"] = f"{source}:{page}:{index}:{digest}"
    return chunks

def current_files() -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in PDF_DIR.rglob("*.pdf")
    }

def index_runbooks() -> dict[str, Any]:
    global indexed_chunks, indexed_files
    pages = load_pdf_documents()
    chunks = chunk_documents(pages)
    backend.index_documents(chunks)
    indexed_chunks = chunks
    indexed_files = current_files()
    return {
        "framework": get_framework(), "vector_store": get_vector_store(),
        "files": len(indexed_files), "pages": len(pages),
        "chunks": len(chunks), "collection": COLLECTION,
    }

async def periodic_indexing():
    while True:
        try:
            if current_files() != indexed_files:
                print("Runbook change detected; rebuilding the index", flush=True)
                await asyncio.to_thread(index_runbooks)
        except Exception as exc:
            print(f"Periodic indexing failed: {exc}", flush=True)
        await asyncio.sleep(300)

@asynccontextmanager
async def lifespan(_: FastAPI):
    global backend
    backend = create_backend("ingestion")
    for _ in range(60):
        if any(PDF_DIR.rglob("*.pdf")):
            break
        await asyncio.sleep(2)
    try:
        await asyncio.to_thread(index_runbooks)
    except Exception as exc:
        print(f"Initial indexing deferred: {exc}", flush=True)
    task = asyncio.create_task(periodic_indexing())
    yield
    task.cancel()

app = FastAPI(title="Runbook RAG Ingestion Service", version="3.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {
        "status": "ok", "service": "ingestion",
        "framework": get_framework(), "vector_store": get_vector_store(),
        "pdf_dir": str(PDF_DIR), "indexed_chunks": len(indexed_chunks),
    }

@app.get("/internal/corpus")
def corpus():
    return {"chunks": [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in indexed_chunks
    ]}

@app.post("/index")
def index():
    if backend is None:
        raise HTTPException(status_code=503, detail="Ingestion backend is not ready")
    try:
        return index_runbooks()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/documents")
def documents():
    return {
        "pdf_directory": str(PDF_DIR),
        "files": sorted(indexed_files),
        "indexed_chunks": len(indexed_chunks),
    }

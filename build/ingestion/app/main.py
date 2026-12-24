import asyncio
import hashlib
import json
import os
import urllib.request
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.backend_factory import create_backend
from common.config import get_framework, get_vector_store

PARSER_API_URL = os.getenv("PARSER_API_URL", "http://rag-parser:8000").rstrip("/")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "eks_runbooks")
SYNC_INTERVAL = int(os.getenv("PARSER_SYNC_INTERVAL", "60"))
INDEX_BATCH_SIZE = max(1, int(os.getenv("INDEX_BATCH_SIZE", "100")))

backend = None
indexed_chunks: list[Document] = []
indexed_files: set[str] = set()
parser_digest: str | None = None
last_index: dict[str, Any] = {}

def fetch_parsed_pages() -> tuple[list[Document], str]:
    with urllib.request.urlopen(
        f"{PARSER_API_URL}/internal/corpus", timeout=60
    ) as response:
        payload = json.loads(response.read().decode("utf-8"))
    raw_pages = payload.get("pages", [])
    digest = hashlib.sha256(
        json.dumps(raw_pages, sort_keys=True).encode("utf-8")
    ).hexdigest()
    pages = [
        Document(
            page_content=item["page_content"],
            metadata=item.get("metadata", {}),
        )
        for item in raw_pages
    ]
    return pages, digest

def chunk_documents(docs: list[Document], document_indexes: dict[str, int], corpus_offset: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for batch_index, chunk in enumerate(chunks):
        corpus_index = corpus_offset + batch_index
        source = chunk.metadata.get("source_file", "unknown.pdf")
        page = chunk.metadata.get("page", 0)
        chunk_index = document_indexes.get(source, 0)
        document_indexes[source] = chunk_index + 1
        digest = hashlib.sha256(chunk.page_content.encode()).hexdigest()[:16]
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["corpus_index"] = corpus_index
        chunk.metadata["chunk_id"] = f"{source}:{page}:{chunk_index}:{digest}"
    return chunks

def index_runbooks(force: bool = False) -> dict[str, Any]:
    global indexed_chunks, indexed_files, parser_digest, last_index
    pages, digest = fetch_parsed_pages()
    if not force and digest == parser_digest:
        return last_index

    chunks: list[Document] = []
    document_indexes: dict[str, int] = {}
    collection_initialized = False
    for offset in range(0, len(pages), INDEX_BATCH_SIZE):
        page_batch = pages[offset : offset + INDEX_BATCH_SIZE]
        chunk_batch = chunk_documents(page_batch, document_indexes, len(chunks))
        if chunk_batch:
            backend.index_documents(chunk_batch, recreate=not collection_initialized)
            collection_initialized = True
            chunks.extend(chunk_batch)
    indexed_chunks = chunks
    indexed_files = {
        doc.metadata.get("source_file", "unknown.pdf") for doc in pages
    }
    parser_digest = digest
    last_index = {
        "framework": get_framework(),
        "vector_store": get_vector_store(),
        "files": len(indexed_files),
        "pages": len(pages),
        "chunks": len(chunks),
        "collection": COLLECTION,
        "parser_digest": digest,
    }
    return last_index

async def periodic_indexing():
    while True:
        try:
            await asyncio.to_thread(index_runbooks)
        except Exception as exc:
            print(f"Parser corpus sync/indexing failed: {exc}", flush=True)
        await asyncio.sleep(SYNC_INTERVAL)

@asynccontextmanager
async def lifespan(_: FastAPI):
    global backend
    backend = create_backend("ingestion")
    try:
        await asyncio.to_thread(index_runbooks, True)
    except Exception as exc:
        print(f"Initial indexing deferred: {exc}", flush=True)
    task = asyncio.create_task(periodic_indexing())
    yield
    task.cancel()

app = FastAPI(title="Runbook RAG Ingestion Service", version="4.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ingestion",
        "framework": get_framework(),
        "vector_store": get_vector_store(),
        "parser_api_url": PARSER_API_URL,
        "indexed_chunks": len(indexed_chunks),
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
        return index_runbooks(force=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/documents")
def documents():
    return {
        "files": sorted(indexed_files),
        "indexed_chunks": len(indexed_chunks),
        "parser_api_url": PARSER_API_URL,
        "last_index": last_index,
    }

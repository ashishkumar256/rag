import asyncio
import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.backend_factory import create_backend
from common.config import get_framework, get_vector_store

PARSED_DIR = Path(os.getenv("PARSED_DIR", "/data/parsed"))
MANIFEST_PATH = PARSED_DIR / "manifest.json"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "eks_runbooks")
INDEX_BATCH_SIZE = max(1, int(os.getenv("INDEX_BATCH_SIZE", "100")))

backend = None
indexed_chunks: list[Document] = []
indexed_files: set[str] = set()
parser_digest: str | None = None
last_index: dict[str, Any] = {}

def read_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        raise RuntimeError(
            f"Parsed corpus manifest not found at {MANIFEST_PATH}; "
            "ensure rag-parser has completed parsing and written to the shared PVC"
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

def iter_page_batches(batch_size: int) -> Iterator[tuple[list[Document], str]]:
    manifest = read_manifest()
    batch: list[Document] = []
    for source in sorted(manifest.get("files", {})):
        item = manifest["files"][source]
        path = PARSED_DIR / item["output"]
        if not path.is_file():
            raise RuntimeError(f"Parsed output for {source} is missing: {path}")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                page = json.loads(line)
                batch.append(Document(
                    page_content=page["page_content"],
                    metadata=page.get("metadata", {}),
                ))
                if len(batch) >= batch_size:
                    yield batch, source
                    batch = []
    if batch:
        yield batch, source if manifest.get("files") else "unknown"

def corpus_digest(manifest: dict[str, Any]) -> str:
    payload = {
        "parser": manifest.get("parser"),
        "files": {
            source: item.get("sha256")
            for source, item in sorted(manifest.get("files", {}).items())
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

def chunk_documents(
    docs: list[Document],
    document_indexes: dict[str, int],
    corpus_offset: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\\n## ", "\\n### ", "\\n", ". ", " ", ""],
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
    manifest = read_manifest()
    digest = corpus_digest(manifest)
    if not force and digest == parser_digest:
        return last_index

    chunks: list[Document] = []
    document_indexes: dict[str, int] = {}
    collection_initialized = False
    page_total = 0
    for page_batch, _ in iter_page_batches(INDEX_BATCH_SIZE):
        chunk_batch = chunk_documents(page_batch, document_indexes, len(chunks))
        page_total += len(page_batch)
        if chunk_batch:
            backend.index_documents(chunk_batch, recreate=not collection_initialized)
            collection_initialized = True
            chunks.extend(chunk_batch)

    indexed_chunks = chunks
    indexed_files = set(manifest.get("files", {}))
    parser_digest = digest
    last_index = {
        "framework": get_framework(), "vector_store": get_vector_store(),
        "files": len(indexed_files), "pages": page_total, "chunks": len(chunks),
        "collection": COLLECTION, "parser_digest": digest,
        "batch_size": INDEX_BATCH_SIZE, "parsed_dir": str(PARSED_DIR),
    }
    return last_index

async def periodic_indexing():
    while True:
        try:
            await asyncio.to_thread(index_runbooks)
        except Exception as exc:
            print(f"Parsed corpus indexing failed: {exc}", flush=True)
        await asyncio.sleep(60)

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

app = FastAPI(title="Runbook RAG Ingestion Service", version="5.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {
        "status": "ok", "service": "ingestion",
        "framework": get_framework(), "vector_store": get_vector_store(),
        "parsed_dir": str(PARSED_DIR), "indexed_chunks": len(indexed_chunks),
        "batch_size": INDEX_BATCH_SIZE,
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
        "files": sorted(indexed_files), "indexed_chunks": len(indexed_chunks),
        "parsed_dir": str(PARSED_DIR), "last_index": last_index,
    }

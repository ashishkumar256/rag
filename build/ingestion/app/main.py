import asyncio
import hashlib
import json
import os
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.backend_factory import create_backend
from common.config import get_framework, get_vector_store

PARSER_API_URL = os.getenv("PARSER_API_URL", "http://rag-parser:8000").rstrip("/")
PARSER_SYNC_INTERVAL = max(15, int(os.getenv("PARSER_SYNC_INTERVAL", "60")))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "eks_runbooks")
INDEX_BATCH_SIZE = max(1, int(os.getenv("INDEX_BATCH_SIZE", "100")))

backend = None
indexed_chunks: list[Document] = []
indexed_files: set[str] = set()
parser_digest: str | None = None
last_index: dict[str, Any] = {}


def parser_get(path: str) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{PARSER_API_URL}{path}",
        headers={"Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def read_parser_manifest() -> dict[str, Any]:
    payload = parser_get("/documents")
    documents = payload.get("documents", [])
    files = {
        item["source_path"]: {
            "id": item["id"],
            "sha256": item.get("sha256"),
            "pages": int(item.get("pages", 0)),
            "filename": item.get("filename"),
        }
        for item in documents
    }
    return {
        "parser": payload.get("parser", "pymupdf"),
        "files": files,
        "errors": payload.get("errors", {}),
    }


def iter_page_batches(
    batch_size: int, manifest: dict[str, Any]
) -> Iterator[list[Document]]:
    for source, item in sorted(manifest.get("files", {}).items()):
        offset = 0
        total_pages = int(item.get("pages", 0))
        while offset < total_pages:
            query = urllib.parse.urlencode({
                "offset": offset,
                "limit": min(batch_size, 500),
            })
            document_id = urllib.parse.quote(item["id"], safe="")
            payload = parser_get(f"/documents/{document_id}/pages?{query}")
            pages = payload.get("pages", [])
            if not pages:
                raise RuntimeError(
                    f"Parser returned no pages for {source} at offset {offset}"
                )
            batch = [
                Document(
                    page_content=page["page_content"],
                    metadata=page.get("metadata", {}),
                )
                for page in pages
            ]
            yield batch
            offset += len(pages)


def corpus_digest(manifest: dict[str, Any]) -> str:
    payload = {
        "parser": manifest.get("parser"),
        "files": {
            source: item.get("sha256")
            for source, item in sorted(manifest.get("files", {}).items())
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def chunk_documents(
    docs: list[Document],
    document_indexes: dict[str, int],
    corpus_offset: int,
) -> list[Document]:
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

    manifest = read_parser_manifest()
    digest = corpus_digest(manifest)
    if not force and digest == parser_digest:
        return last_index

    chunks: list[Document] = []
    document_indexes: dict[str, int] = {}
    page_total = 0

    # Stable chunk IDs make replay safe. Never recreate the vector collection
    # just because this process restarted or the parser corpus changed.
    for page_batch in iter_page_batches(INDEX_BATCH_SIZE, manifest):
        chunk_batch = chunk_documents(page_batch, document_indexes, len(chunks))
        page_total += len(page_batch)
        if chunk_batch:
            backend.index_documents(chunk_batch, recreate=False)
            chunks.extend(chunk_batch)

    indexed_chunks = chunks
    indexed_files = set(manifest.get("files", {}))
    parser_digest = digest
    last_index = {
        "framework": get_framework(),
        "vector_store": get_vector_store(),
        "files": len(indexed_files),
        "pages": page_total,
        "chunks": len(chunks),
        "collection": COLLECTION,
        "parser_digest": digest,
        "batch_size": INDEX_BATCH_SIZE,
    }
    return last_index


async def periodic_indexing():
    while True:
        try:
            await asyncio.to_thread(index_runbooks)
        except Exception as exc:
            print(f"Parsed corpus indexing failed: {exc}", flush=True)
        await asyncio.sleep(PARSER_SYNC_INTERVAL)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global backend
    backend = create_backend("ingestion")
    try:
        await asyncio.to_thread(index_runbooks)
    except Exception as exc:
        print(f"Initial indexing deferred: {exc}", flush=True)
    task = asyncio.create_task(periodic_indexing())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="Runbook RAG Ingestion Service", version="6.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ingestion",
        "framework": get_framework(),
        "vector_store": get_vector_store(),
        "parser_api": PARSER_API_URL,
        "indexed_chunks": len(indexed_chunks),
        "batch_size": INDEX_BATCH_SIZE,
    }


@app.get("/internal/corpus")
def corpus():
    return {
        "chunks": [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in indexed_chunks
        ]
    }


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
        "parser_api": PARSER_API_URL,
        "last_index": last_index,
    }

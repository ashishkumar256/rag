import asyncio
import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.backend_factory import create_backend
from common.config import get_framework, get_vector_store
from common.qdrant_hybrid import ensure_bm25_index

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
index_lock = Lock()
status_lock = Lock()
readiness_event = asyncio.Event()
dependency_status: dict[str, str] = {
    "parser_api": "starting",
    "vector_db": "starting",
    "embedding_model": "starting",
}

index_status: dict[str, Any] = {
    "status": "idle",
    "stage": "waiting",
    "started_at": None,
    "completed_at": None,
    "error": None,
    "files_total": 0,
    "files_processed": 0,
    "pages_total": 0,
    "pages_processed": 0,
    "chunks_generated": 0,
    "chunks_indexed": 0,
    "embeddings_generated": 0,
    "collection": COLLECTION,
}


def check_http(url: str, timeout: float = 3.0) -> bool:
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout):
            return True
    except Exception:
        return False


def check_dependencies() -> dict[str, str]:
    parser_ok = check_http(f"{PARSER_API_URL}/health/live")
    if get_vector_store() == "qdrant":
        vector_url = os.getenv("QDRANT_URL", "http://rag-vectordb-qdrant:6333").rstrip("/")
        vector_ok = check_http(f"{vector_url}/healthz")
    else:
        host = os.getenv("CHROMA_HOST", "rag-vectordb-chroma")
        port = os.getenv("CHROMA_PORT", "8000")
        vector_ok = check_http(f"http://{host}:{port}/api/v1/heartbeat")
    return {
        "parser_api": "available" if parser_ok else "unavailable",
        "vector_db": "available" if vector_ok else "unavailable",
        "embedding_model": "loaded" if backend is not None else "not_loaded",
    }


async def dependency_monitor() -> None:
    while True:
        try:
            dependency_status.update(await asyncio.to_thread(check_dependencies))
        except Exception as exc:
            print(f"Dependency health check failed: {exc}", flush=True)
        if all(value in ("available", "loaded") for value in dependency_status.values()):
            readiness_event.set()
        await asyncio.sleep(10)


def update_index_status(**updates: Any) -> None:
    with status_lock:
        index_status.update(updates)


def get_index_status() -> dict[str, Any]:
    with status_lock:
        return dict(index_status)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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



def existing_qdrant_chunk_ids() -> set[str]:
    """Read stable chunk IDs from Qdrant so a restarted ingestion pod avoids re-embedding."""
    base_url = os.getenv("QDRANT_URL", "http://rag-vectordb-qdrant:6333").rstrip("/")
    collection = urllib.parse.quote(os.getenv("QDRANT_COLLECTION", COLLECTION), safe="")
    existing: set[str] = set()
    offset = None
    while True:
        payload: dict[str, Any] = {
            "limit": 1000,
            "with_payload": True,
            "with_vector": False,
        }
        if offset is not None:
            payload["offset"] = offset
        request = urllib.request.Request(
            f"{base_url}/collections/{collection}/points/scroll",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8")).get("result", {})
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return set()
            raise
        points = result.get("points", [])
        for point in points:
            point_payload = point.get("payload") or {}
            meta = point_payload.get("meta") or {}
            chunk_id = meta.get("chunk_id") or point_payload.get("id")
            if chunk_id:
                existing.add(str(chunk_id))
        offset = result.get("next_page_offset")
        if offset is None or not points:
            break
    return existing


def _index_runbooks(force: bool = False) -> dict[str, Any]:
    global indexed_chunks, indexed_files, parser_digest, last_index

    manifest = read_parser_manifest()
    digest = corpus_digest(manifest)
    files_total = len(manifest.get("files", {}))
    pages_total = sum(
        int(item.get("pages", 0)) for item in manifest.get("files", {}).values()
    )
    update_index_status(
        stage="fetching_and_chunking",
        files_total=files_total,
        pages_total=pages_total,
        collection=COLLECTION,
    )
    if not force and digest == parser_digest:
        if get_vector_store() == "qdrant":
            update_index_status(stage="building_bm25_index")
            ensure_bm25_index(os.getenv("QDRANT_URL", "http://rag-vectordb-qdrant:6333"), COLLECTION)
        return last_index

    chunks: list[Document] = []
    document_indexes: dict[str, int] = {}
    existing_chunk_ids = (
        existing_qdrant_chunk_ids() if get_vector_store() == "qdrant" else set()
    )
    embeddings_generated = 0
    page_total = 0
    processed_files: set[str] = set()

    # Stable chunk IDs make replay safe. Never recreate the vector collection
    # just because this process restarted or the parser corpus changed.
    for page_batch in iter_page_batches(INDEX_BATCH_SIZE, manifest):
        chunk_batch = chunk_documents(page_batch, document_indexes, len(chunks))
        page_total += len(page_batch)
        processed_files.update(
            doc.metadata.get("source_file", "unknown.pdf") for doc in page_batch
        )
        update_index_status(
            files_processed=len(processed_files),
            pages_processed=page_total,
            chunks_generated=len(chunks) + len(chunk_batch),
            stage="embedding_and_indexing" if chunk_batch else "fetching_and_chunking",
        )
        if chunk_batch:
            new_chunk_batch = [
                chunk for chunk in chunk_batch
                if chunk.metadata.get("chunk_id") not in existing_chunk_ids
            ]
            if new_chunk_batch:
                backend.index_documents(new_chunk_batch, recreate=False)
                existing_chunk_ids.update(
                    chunk.metadata.get("chunk_id") for chunk in new_chunk_batch
                )
                embeddings_generated += len(new_chunk_batch)
            chunks.extend(chunk_batch)
            update_index_status(
                chunks_indexed=len(chunks),
                embeddings_generated=embeddings_generated,
            )

    if get_vector_store() == "qdrant":
        update_index_status(stage="building_bm25_index")
        ensure_bm25_index(os.getenv("QDRANT_URL", "http://rag-vectordb-qdrant:6333"), COLLECTION)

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



def index_runbooks(force: bool = False) -> dict[str, Any]:
    if not index_lock.acquire(blocking=False):
        return get_index_status()

    now = utc_now()
    update_index_status(
        status="running",
        stage="starting",
        started_at=now,
        completed_at=None,
        error=None,
        files_total=0,
        files_processed=0,
        pages_total=0,
        pages_processed=0,
        chunks_generated=0,
        chunks_indexed=0,
        embeddings_generated=0,
        collection=COLLECTION,
    )
    try:
        result = _index_runbooks(force=force)
        current = get_index_status()
        update_index_status(
            status="completed",
            stage="completed",
            completed_at=utc_now(),
            files_processed=current["files_total"],
            pages_processed=current["pages_total"],
            chunks_generated=result.get("chunks", current["chunks_generated"]),
            chunks_indexed=result.get("chunks", current["chunks_indexed"]),
            embeddings_generated=result.get("chunks", current["embeddings_generated"]),
        )
        return result
    except Exception as exc:
        update_index_status(
            status="failed",
            stage="failed",
            completed_at=utc_now(),
            error=str(exc),
        )
        raise
    finally:
        index_lock.release()


async def periodic_indexing():
    # Wait until Kubernetes has successfully called /health (readiness probe).
    # A short grace period lets the successful probe be recorded before indexing
    # consumes CPU and memory.
    await readiness_event.wait()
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
    dependency_task = asyncio.create_task(dependency_monitor())
    task = asyncio.create_task(periodic_indexing())
    yield
    task.cancel()
    dependency_task.cancel()
    await asyncio.gather(task, dependency_task, return_exceptions=True)


app = FastAPI(title="Runbook RAG Ingestion Service", version="6.0.0", lifespan=lifespan)


@app.get("/health/live")
def health_live():
    return {"status": "ok", "service": "ingestion"}


@app.get("/health/ready")
def health_ready():
    unavailable = {
        name: value for name, value in dependency_status.items()
        if value not in ("available", "loaded")
    }
    if unavailable:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "dependencies": dependency_status},
        )
    readiness_event.set()
    return {"status": "ready", "service": "ingestion", "dependencies": dependency_status}


@app.get("/health/status")
def health_status():
    return {
        "service": "ingestion",
        "dependencies": dependency_status,
        "indexing": get_index_status(),
    }


@app.get("/health")
def health():
    return health_ready()


@app.get("/internal/corpus")
def corpus():
    return {
        "chunks": [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in indexed_chunks
        ]
    }


@app.get("/index/status")
def index_status_endpoint():
    return get_index_status()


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

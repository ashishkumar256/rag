import asyncio
import hashlib
import json
import os
import urllib.request
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from common.backend_factory import create_backend
from common.config import get_framework, get_vector_store
from common.qdrant_hybrid import bm25_index_ready
from common.schemas import AskRequest, AskResponse, Source

STORE_API_URL = os.getenv("STORE_API_URL", "http://rag-ingestion:8000").rstrip("/")
TOP_K = int(os.getenv("TOP_K", "5"))

backend = None
indexed_chunks: list[dict] = []
indexed_files: set[str] = set()
corpus_digest: str | None = None
dependency_status: dict[str, str] = {
    "vector_db": "starting",
    "embedding_model": "starting",
    "reranker": "loading",
    "ingestion_api": "not_required",
}


def check_http(url: str, timeout: float = 3.0) -> bool:
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout):
            return True
    except Exception:
        return False


def check_dependencies() -> dict[str, str]:
    if get_vector_store() == "qdrant":
        qdrant_url = os.getenv("QDRANT_URL", "http://rag-vectordb-qdrant:6333").rstrip("/")
        vector_ok = check_http(f"{qdrant_url}/healthz")
        if vector_ok:
            collection = os.getenv("QDRANT_COLLECTION", os.getenv("CHROMA_COLLECTION", "eks_runbooks"))
            vector_ok = bm25_index_ready(qdrant_url, collection)
    else:
        host = os.getenv("CHROMA_HOST", "rag-vectordb-chroma")
        port = os.getenv("CHROMA_PORT", "8000")
        vector_ok = check_http(f"http://{host}:{port}/api/v1/heartbeat")
    ingestion_ok = (
        check_http(f"{STORE_API_URL}/internal/corpus")
        if get_vector_store() != "qdrant" else True
    )
    return {
        "vector_db": "available" if vector_ok else "unavailable",
        "embedding_model": "loaded" if backend is not None else "not_loaded",
        "reranker": "loaded" if backend is not None and getattr(backend, "reranker", None) is not None else "not_loaded",
        "ingestion_api": "available" if ingestion_ok else ("not_required" if get_vector_store() == "qdrant" else "unavailable"),
    }


async def dependency_monitor():
    while True:
        try:
            dependency_status.update(await asyncio.to_thread(check_dependencies))
        except Exception as exc:
            print(f"Search dependency health check failed: {exc}", flush=True)
        await asyncio.sleep(10)


def sync_corpus_from_ingestion() -> None:
    global indexed_chunks, indexed_files, corpus_digest
    with urllib.request.urlopen(f"{STORE_API_URL}/internal/corpus", timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    chunks = payload.get("chunks", [])
    digest = hashlib.sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()
    if digest == corpus_digest:
        return
    backend.refresh_vectorstore()
    backend.load_corpus(chunks)
    indexed_chunks = chunks
    indexed_files = {
        item.get("metadata", {}).get("source_file", "unknown.pdf")
        for item in chunks
    }
    corpus_digest = digest

async def periodic_corpus_sync():
    while True:
        try:
            await asyncio.to_thread(sync_corpus_from_ingestion)
        except Exception as exc:
            print(f"Ingestion corpus sync failed: {exc}", flush=True)
        await asyncio.sleep(60)

async def reranker_initialization_loop():
    """Load or recover the mandatory reranker without blocking FastAPI startup."""
    retry_delay = 5
    while True:
        if backend is not None and getattr(backend, "reranker", None) is None:
            try:
                await asyncio.to_thread(backend.initialize_reranker)
                print("Reranker is loaded and validated; Search can become Ready", flush=True)
                retry_delay = 5
            except Exception as exc:
                print(f"Reranker initialization failed: {exc}. Retrying in {retry_delay}s", flush=True)
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 60)
                continue
        await asyncio.sleep(5)

@asynccontextmanager
async def lifespan(_: FastAPI):
    global backend
    backend = create_backend("search")
    reranker_task = asyncio.create_task(reranker_initialization_loop())
    dependency_task = asyncio.create_task(dependency_monitor())
    corpus_task = None
    if get_vector_store() != "qdrant":
        try:
            await asyncio.to_thread(sync_corpus_from_ingestion)
        except Exception as exc:
            print(f"Initial corpus sync deferred: {exc}", flush=True)
        corpus_task = asyncio.create_task(periodic_corpus_sync())
    yield
    reranker_task.cancel()
    dependency_task.cancel()
    if corpus_task is not None:
        corpus_task.cancel()
    await asyncio.gather(
        *(task for task in (reranker_task, dependency_task, corpus_task) if task is not None),
        return_exceptions=True,
    )

app = FastAPI(title="Runbook RAG Search Service", version="3.0.0", lifespan=lifespan)

@app.get("/health/live")
def health_live():
    return {"status": "ok", "service": "search"}


@app.get("/health/ready")
def health_ready():
    dependencies = dict(dependency_status)
    if backend is not None and getattr(backend, "reranker", None) is None:
        dependencies["reranker"] = "not_loaded"
    unavailable = {
        name: value for name, value in dependencies.items()
        if value not in ("available", "loaded", "not_required")
    }
    if unavailable:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "dependencies": dependencies},
        )
    return {"status": "ready", "service": "search", "dependencies": dependencies}


@app.get("/health/status")
def health_status():
    return {
        "service": "search",
        "dependencies": dependency_status,
        "indexed_chunks": len(indexed_chunks),
        "indexed_files": sorted(indexed_files),
    }


@app.get("/health")
def health():
    return health_ready()


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    health_ready()
    try:
        retrieved = backend.retrieve(request.question, request.top_k or TOP_K)
        if not retrieved:
            raise HTTPException(status_code=404, detail="No matching runbook content found")
        answer = backend.generate_answer(request.question, retrieved)
        sources = []
        seen = set()
        for doc in retrieved:
            metadata = doc.metadata if hasattr(doc, "metadata") else doc.meta
            content = doc.page_content if hasattr(doc, "page_content") else doc.content
            chunk_index = metadata.get("chunk_index")
            if chunk_index is None:
                raise ValueError(
                    "Retrieved chunk is missing chunk_index; re-run ingestion to rebuild the index"
                )
            chunk_index = int(chunk_index)
            corpus_index = metadata.get("corpus_index")
            if corpus_index is None:
                raise ValueError(
                    "Retrieved chunk is missing corpus_index; re-run ingestion to rebuild the index"
                )
            corpus_index = int(corpus_index)
            chunk_id = metadata.get("chunk_id") or (
                metadata.get("source_file"), chunk_index
            )
            if chunk_id not in seen:
                seen.add(chunk_id)
                sources.append(Source(
                    file=metadata.get("source_file") or "unknown.pdf",
                    page_index=int(metadata.get("page", 0)),
                    chunk_index=chunk_index,
                    corpus_index=corpus_index,
                    text=content,
                    vector_score=round(float(metadata["vector_score"]), 6) if metadata.get("vector_score") is not None else None,
                    bm25_score=round(float(metadata["bm25_score"]), 6) if metadata.get("bm25_score") is not None else None,
                    rrf_score=round(float(metadata["rrf_score"]), 6) if metadata.get("rrf_score") is not None else None,
                    reranker_score=round(float(metadata["reranker_score"]), 6) if metadata.get("reranker_score") is not None else None,
                ))
        return AskResponse(answer=answer, sources=sources)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/documents")
def documents():
    if get_vector_store() == "qdrant":
        request = urllib.request.Request(
            f"{os.getenv('QDRANT_URL', 'http://rag-vectordb-qdrant:6333').rstrip('/')}/collections/{os.getenv('QDRANT_COLLECTION', os.getenv('CHROMA_COLLECTION', 'eks_runbooks'))}",
            headers={"Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                info = json.loads(response.read().decode("utf-8")).get("result", {})
            return {"files": [], "indexed_chunks": info.get("points_count", 0)}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Qdrant is unavailable: {exc}")
    return {
        "files": sorted(indexed_files),
        "indexed_chunks": len(indexed_chunks),
    }

import asyncio
import hashlib
import json
import os
import uuid
import urllib.request
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from common.backend_factory import create_backend
from common.config import get_vector_store
from common.qdrant_hybrid import bm25_index_ready
from common.schemas import AskRequest, AskResponse, Source
from common.checkpoints import checkpoint, checkpoint_status, checkpoint_store_ready

CHUNKER_API_URL = os.getenv("CHUNKER_API_URL", "http://rag-chunker:8000").rstrip("/")
DISTILLER_API_URL = os.getenv("DISTILLER_API_URL", "http://rag-distiller:8000").rstrip("/")
TOP_K = int(os.getenv("TOP_K", "5"))

backend = None
indexed_chunks: list[dict] = []
indexed_files: set[str] = set()
corpus_digest: str | None = None
dependency_status: dict[str, str] = {
    "vector_db": "starting",
    "embedding_model": "starting",
    "distiller": "loading",
    "chunker_api": "starting",
    "corpus": "starting",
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
    # Qdrant is queried directly by Retrieval. Chunker is an ingestion dependency,
    # not a query-time dependency. Chroma still needs Chunker for corpus sync.
    chunker_ok = (
        check_http(f"{CHUNKER_API_URL}/health/ready")
        if get_vector_store() != "qdrant"
        else None
    )
    distiller_ok = check_http(f"{DISTILLER_API_URL}/health/ready")
    return {
        "vector_db": "available" if vector_ok else "unavailable",
        "embedding_model": "loaded" if backend is not None else "not_loaded",
        "distiller": "available" if distiller_ok else "unavailable",
        "chunker_api": (
            "available" if chunker_ok else "unavailable"
        ) if chunker_ok is not None else "not_required",
        "corpus": "not_required" if get_vector_store() == "qdrant" else ("loaded" if corpus_digest is not None else "not_loaded"),
        "checkpoint_store": "available" if checkpoint_store_ready() else "unavailable",
    }


async def dependency_monitor():
    while True:
        try:
            dependency_status.update(await asyncio.to_thread(check_dependencies))
        except Exception as exc:
            print(f"Retrieval dependency health check failed: {exc}", flush=True)
        await asyncio.sleep(10)


def sync_corpus_from_chunker() -> None:
    global indexed_chunks, indexed_files, corpus_digest
    with urllib.request.urlopen(f"{CHUNKER_API_URL}/internal/corpus", timeout=30) as response:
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
            await asyncio.to_thread(sync_corpus_from_chunker)
        except Exception as exc:
            print(f"Chunker corpus sync failed: {exc}", flush=True)
        await asyncio.sleep(60)

@asynccontextmanager
async def lifespan(_: FastAPI):
    global backend
    backend = create_backend("retrieval")
    dependency_task = asyncio.create_task(dependency_monitor())
    corpus_task = None
    if get_vector_store() != "qdrant":
        try:
            await asyncio.to_thread(sync_corpus_from_chunker)
        except Exception as exc:
            print(f"Initial corpus sync deferred: {exc}", flush=True)
        corpus_task = asyncio.create_task(periodic_corpus_sync())
    yield
    dependency_task.cancel()
    if corpus_task is not None:
        corpus_task.cancel()
    await asyncio.gather(
        *(task for task in (dependency_task, corpus_task) if task is not None),
        return_exceptions=True,
    )

app = FastAPI(title="Runbook RAG Retrieval Service", version="3.0.0", lifespan=lifespan)

@app.get("/health/live")
def health_live():
    return {"status": "ok", "service": "retrieval"}


@app.get("/health/ready")
def health_ready():
    dependencies = dict(dependency_status)
    unavailable = {
        name: value for name, value in dependencies.items()
        if value not in ("available", "loaded", "not_required")
    }
    if unavailable:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "dependencies": dependencies},
        )
    return {"status": "ready", "service": "retrieval", "dependencies": dependencies}


@app.get("/health/status")
def health_status():
    return {
        "service": "retrieval",
        "dependencies": dependency_status,
        "indexed_chunks": len(indexed_chunks),
        "indexed_files": sorted(indexed_files),
        "checkpoint": checkpoint_status("retrieval"),
    }


@app.get("/health")
def health():
    return health_ready()


@app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
def ask(request: AskRequest):
    health_ready()
    request_id = str(uuid.uuid4())
    checkpoint("retrieval", request_id, "request", "in_progress")
    try:
        requested_top_k = request.top_k if request.top_k is not None else TOP_K
        candidate_limit = max(requested_top_k * 3, 15)
        retrieved = backend.retrieve(request.question, candidate_limit)
        if not retrieved:
            raise HTTPException(status_code=404, detail="No matching runbook content found")
        docs_payload = [
            {"index": index, "text": doc.page_content if hasattr(doc, "page_content") else doc.content}
            for index, doc in enumerate(retrieved)
        ]
        rerank_request = urllib.request.Request(
            f"{DISTILLER_API_URL}/rerank",
            data=json.dumps({"question": request.question, "documents": docs_payload}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(rerank_request, timeout=120) as response:
            ranked = json.loads(response.read().decode("utf-8")).get("documents", [])
        retrieved = [retrieved[int(item["index"])] for item in ranked]
        for doc, item in zip(retrieved, ranked):
            metadata = doc.metadata if hasattr(doc, "metadata") else doc.meta
            metadata["reranker_score"] = float(item["reranker_score"])
        retrieved = retrieved[:requested_top_k]

        answer = (
            backend.generate_answer(request.question, retrieved)
            if request.generate_answer
            else None
        )

        sources = None
        if request.include_chunks:
            sources = []
            seen = set()
            for doc in retrieved:
                metadata = doc.metadata if hasattr(doc, "metadata") else doc.meta
                chunk_content = doc.page_content if hasattr(doc, "page_content") else doc.content
                chunk_index = metadata.get("chunk_index")
                if chunk_index is None:
                    raise ValueError(
                        "Retrieved chunk is missing chunk_index; re-run the chunker and embedder pipeline to rebuild the index"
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
                        text=chunk_content,
                        vector_score=round(float(metadata["vector_score"]), 6) if metadata.get("vector_score") is not None else None,
                        bm25_score=round(float(metadata["bm25_score"]), 6) if metadata.get("bm25_score") is not None else None,
                        rrf_score=round(float(metadata["rrf_score"]), 6) if metadata.get("rrf_score") is not None else None,
                        reranker_score=round(float(metadata["reranker_score"]), 6) if metadata.get("reranker_score") is not None else None,
                    ))
        checkpoint("retrieval", request_id, "request", "completed", sources=len(sources or []))
        return AskResponse(answer=answer, sources=sources)
    except HTTPException as exc:
        checkpoint("retrieval", request_id, "request", "failed", error=str(exc.detail))
        raise
    except Exception as exc:
        checkpoint("retrieval", request_id, "request", "failed", error=str(exc))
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

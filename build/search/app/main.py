import asyncio
import hashlib
import json
import os
import urllib.request
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from common.backend_factory import create_backend
from common.config import get_framework, get_vector_store
from common.schemas import AskRequest, AskResponse, Source

STORE_API_URL = os.getenv("STORE_API_URL", "http://rag-ingestion:8000").rstrip("/")
TOP_K = int(os.getenv("TOP_K", "5"))

backend = None
indexed_chunks: list[dict] = []
indexed_files: set[str] = set()
corpus_digest: str | None = None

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

@asynccontextmanager
async def lifespan(_: FastAPI):
    global backend
    backend = create_backend("search")
    try:
        await asyncio.to_thread(sync_corpus_from_ingestion)
    except Exception as exc:
        print(f"Initial corpus sync deferred: {exc}", flush=True)
    task = asyncio.create_task(periodic_corpus_sync())
    yield
    task.cancel()

app = FastAPI(title="Runbook RAG Search Service", version="3.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    if not indexed_chunks:
        raise HTTPException(status_code=503, detail="Search corpus is not synchronized yet")
    return {
        "status": "ok", "service": "search",
        "framework": get_framework(), "vector_store": get_vector_store(),
        "indexed_chunks": len(indexed_chunks),
    }

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if backend is None:
        raise HTTPException(status_code=503, detail="Search backend is not ready")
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
    return {
        "files": sorted(indexed_files),
        "indexed_chunks": len(indexed_chunks),
    }

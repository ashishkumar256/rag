import os
import hashlib
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document

from common.backend_factory import create_backend
from common.config import get_vector_store
from common.qdrant_hybrid import ensure_bm25_index
from common.checkpoints import checkpoint, checkpoint_done, checkpoint_status, checkpoint_store_ready

backend = None
index_status = {
    "state": "idle", "run_id": None, "received": 0, "stored": 0,
    "failed": 0, "pending": 0, "last_run": None, "errors": [],
}

@asynccontextmanager
async def lifespan(app):
    global backend
    backend = create_backend("embedder")
    yield

app = FastAPI(title="RAG Embedder", version="1.1.0", lifespan=lifespan)

@app.get("/health/live")
def live():
    return {"status": "ok", "service": "embedder"}

@app.get("/health/ready")
def ready():
    if backend is None:
        raise HTTPException(503, detail="Embedding backend is not initialized")
    if not checkpoint_store_ready():
        raise HTTPException(503, detail="Valkey checkpoint store is unavailable")
    return {"status": "ready", "service": "embedder"}

@app.get("/index/status")
def get_index_status():
    result=dict(index_status)
    result["checkpoint"]=checkpoint_status("embedder")
    return result

@app.post("/index/complete")
def complete_index(payload: dict):
    run_id = payload.get("run_id")
    if not run_id or index_status["run_id"] != run_id:
        raise HTTPException(409, detail="Unknown or stale indexing run_id")
    if index_status["pending"] != 0:
        raise HTTPException(409, detail={
            "message": "Cannot complete while batches are pending",
            "index_status": index_status,
        })
    index_status["state"] = (
        "completed" if index_status["failed"] == 0 else "completed_with_errors"
    )
    index_status["last_run"] = datetime.now(timezone.utc).isoformat()
    return index_status

@app.post("/index")
def index(payload: dict):
    if backend is None:
        raise HTTPException(503, detail="Embedding backend is not ready")
    items = payload.get("chunks", [])
    run_id = payload.get("run_id") or str(uuid.uuid4())
    if index_status["run_id"] != run_id:
        index_status.update({
            "state": "indexing", "run_id": run_id, "received": 0,
            "stored": 0, "failed": 0, "pending": 0, "errors": [],
            "last_run": None,
        })
    chunk_ids = [str(item.get("metadata", {}).get("chunk_id", "")) for item in items]
    batch_key = hashlib.sha256("|".join(chunk_ids).encode()).hexdigest()
    if checkpoint_done("embedder", run_id, batch_key):
        index_status["received"] += len(items)
        index_status["stored"] += len(items)
        return {"status": "already_stored", "run_id": run_id, "received": len(items), "stored": len(items), "failed": 0}
    index_status["received"] += len(items)
    index_status["pending"] += len(items)
    checkpoint("embedder", run_id, batch_key, "in_progress", chunks=len(items))
    try:
        docs = [
            Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
            for item in items
        ]
        if docs:
            # A successful return means the selected vector-store backend
            # acknowledged the indexing/upsert operation.
            backend.index_documents(docs, recreate=False)
        if get_vector_store() == "qdrant":
            ensure_bm25_index(
                os.getenv("QDRANT_URL", "http://rag-vectordb-qdrant:6333"),
                os.getenv("QDRANT_COLLECTION", "eks_runbooks"),
            )
        checkpoint("embedder", run_id, batch_key, "completed", chunks=len(docs), chunk_ids=chunk_ids)
        index_status["stored"] += len(docs)
        index_status["pending"] -= len(docs)
        index_status["state"] = "indexing"
        return {
            "status": "stored", "run_id": run_id, "received": len(docs),
            "stored": len(docs), "failed": 0,
        }
    except Exception as exc:
        checkpoint("embedder", run_id, batch_key, "failed", chunks=len(items), error=str(exc))
        failed = len(items)
        index_status["failed"] += failed
        index_status["pending"] -= failed
        index_status["state"] = "completed_with_errors"
        index_status["errors"].append({
            "stage": "embedding_or_vector_store_upsert",
            "count": failed, "error": str(exc),
        })
        index_status["last_run"] = datetime.now(timezone.utc).isoformat()
        raise HTTPException(500, detail={
            "message": "Embedding or vector-store write failed",
            "run_id": run_id, "failed": failed, "index_status": index_status,
        })

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from common.backend_factory import create_backend
from common.config import get_vector_store
from common.qdrant_hybrid import ensure_bm25_index

backend=None
@asynccontextmanager
async def lifespan(app):
    global backend
    backend=create_backend("ingestion")
    yield
app=FastAPI(title="RAG Embedder",version="1.0.0",lifespan=lifespan)
@app.get("/health/live")
def live(): return {"status":"ok","service":"embedder"}
@app.get("/health/ready")
def ready():
    if backend is None: raise HTTPException(503,detail="Embedding backend is not initialized")
    return {"status":"ready","service":"embedder"}
@app.post("/index")
def index(payload:dict):
    if backend is None: raise HTTPException(503,detail="Embedding backend is not ready")
    items=payload.get("chunks",[])
    try:
        docs=[Document(page_content=x["page_content"],metadata=x.get("metadata",{})) for x in items]
        if docs: backend.index_documents(docs,recreate=False)
        if get_vector_store()=="qdrant":
            ensure_bm25_index(os.getenv("QDRANT_URL","http://rag-vectordb-qdrant:6333"),os.getenv("QDRANT_COLLECTION","eks_runbooks"))
        return {"status":"indexed","chunks":len(docs),"parser_digest":payload.get("parser_digest")}
    except Exception as e: raise HTTPException(500,detail=str(e))

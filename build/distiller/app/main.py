import asyncio, os, uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from common.checkpoints import checkpoint, checkpoint_status, checkpoint_store_ready
from fastembed.rerank.cross_encoder import TextCrossEncoder

MODEL=os.getenv("RERANKER_MODEL","BAAI/bge-reranker-base")
model=None; state={"status":"loading","error":None}
async def load():
    global model
    delay=5
    while model is None:
        try:
            candidate=await asyncio.to_thread(TextCrossEncoder,model_name=MODEL)
            scores=await asyncio.to_thread(lambda: list(candidate.rerank("initialization check",["reranker initialization check"])))
            if len(scores)!=1: raise RuntimeError("Reranker smoke test failed")
            model=candidate; state.update({"status":"ready","error":None})
        except Exception as e:
            state.update({"status":"error","error":str(e)})
            await asyncio.sleep(delay); delay=min(delay*2,60)
@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(load()); yield; task.cancel(); await asyncio.gather(task,return_exceptions=True)
app=FastAPI(title="RAG Distiller",version="1.0.0",lifespan=lifespan)
@app.get("/health/live")
def live(): return {"status":"ok","service":"distiller"}
@app.get("/health/ready")
def ready():
    if model is None: raise HTTPException(503,detail=state)
    if not checkpoint_store_ready(): raise HTTPException(503,detail="Valkey checkpoint store is unavailable")
    return {"status":"ready","service":"distiller","model":MODEL}
@app.get("/health/status")
def status():
    return {**state, "checkpoint": checkpoint_status("distiller")}
@app.post("/rerank")
def rerank(payload:dict):
    if model is None: raise HTTPException(503,detail="Reranker model is not ready")
    question=payload.get("question",""); docs=payload.get("documents",[])
    if not question or not isinstance(docs,list): raise HTTPException(400,detail="question and documents are required")
    request_id = str(uuid.uuid4())
    checkpoint("distiller", request_id, "request", "in_progress", documents=len(docs))
    try:
        scores=list(model.rerank(question,[str(x.get("text","")) for x in docs]))
        if len(scores)!=len(docs): raise RuntimeError("Reranker returned an unexpected number of scores")
        ranked=[]
        for doc,score in zip(docs,scores):
            item=dict(doc); item["reranker_score"]=float(score); ranked.append(item)
        ranked.sort(key=lambda x:x["reranker_score"],reverse=True)
        checkpoint("distiller", request_id, "request", "completed", documents=len(ranked))
        return {"documents":ranked}
    except Exception as e:
        checkpoint("distiller", request_id, "request", "failed", error=str(e))
        raise HTTPException(503,detail=f"Reranker inference failed: {e}")

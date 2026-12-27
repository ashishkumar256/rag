import asyncio, hashlib, json, os, urllib.parse, urllib.request, uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from common.checkpoints import checkpoint, checkpoint_done, checkpoint_status, checkpoint_store_ready

PARSER_URL=os.getenv("PARSER_API_URL","http://rag-parser:8000").rstrip("/")
EMBEDDER_URL=os.getenv("EMBEDDER_API_URL","http://rag-embedder:8000").rstrip("/")
INTERVAL=max(15,int(os.getenv("PARSER_SYNC_INTERVAL","60")))
BATCH_SIZE=max(1,int(os.getenv("CHUNK_BATCH_SIZE","100")))
CHUNK_SIZE=int(os.getenv("CHUNK_SIZE","900")); CHUNK_OVERLAP=int(os.getenv("CHUNK_OVERLAP","150"))
chunks=[]; files=[]; digest=None
status={"state":"starting","run_id":None,"files":0,"chunks":0,"received":0,"stored":0,"failed":0,"pending":0,"last_run":None,"error":None}

def get(path):
    with urllib.request.urlopen(PARSER_URL+path,timeout=120) as r: return json.loads(r.read())

def post(path,payload):
    req=urllib.request.Request(EMBEDDER_URL+path,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"},method="POST")
    with urllib.request.urlopen(req,timeout=300) as r: return json.loads(r.read())

def sync():
    global chunks, files, digest
    manifest=get("/documents")
    documents=manifest.get("documents",[])
    new_files=sorted({item.get("filename") or item["source_path"] for item in documents})
    new_digest=hashlib.sha256(json.dumps({"parser":manifest.get("parser"),"files":[(item.get("source_path"),item.get("sha256")) for item in documents]},sort_keys=True).encode()).hexdigest()
    if new_digest==digest:
        if status["state"] not in ("error","indexing"):
            status["state"]="completed"
        return status

    run_id=new_digest
    status.update({"state":"indexing","run_id":run_id,"files":len(documents),"chunks":0,"received":0,"stored":0,"failed":0,"pending":0,"last_run":None,"error":None})
    splitter=RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,chunk_overlap=CHUNK_OVERLAP,separators=["\n## ","\n### ","\n",". "," ",""])
    per_file={}; output=[]; corpus_index=0
    try:
        for item in documents:
            offset=0; total_pages=int(item.get("pages",0))
            while offset<total_pages:
                query=urllib.parse.urlencode({"offset":offset,"limit":min(BATCH_SIZE,500)})
                document_id=urllib.parse.quote(item["id"],safe="")
                page_data=get(f"/documents/{document_id}/pages?{query}").get("pages",[])
                if not page_data:
                    raise RuntimeError(f"Parser returned no pages for {item.get('filename')} at {offset}")
                page_docs=[Document(page_content=page["page_content"],metadata=page.get("metadata",{})) for page in page_data]
                split_batch=splitter.split_documents(page_docs); batch_chunks=[]
                for doc in split_batch:
                    source=doc.metadata.get("source_file","unknown.pdf"); page=int(doc.metadata.get("page",0))
                    chunk_index=per_file.get(source,0); per_file[source]=chunk_index+1
                    suffix=hashlib.sha256(doc.page_content.encode()).hexdigest()[:16]
                    doc.metadata.update({"chunk_index":chunk_index,"corpus_index":corpus_index,"chunk_id":f"{source}:{page}:{chunk_index}:{suffix}"})
                    record={"page_content":doc.page_content,"metadata":doc.metadata}
                    output.append(record); batch_chunks.append(record); corpus_index+=1
                for chunk_offset in range(0,len(batch_chunks),BATCH_SIZE):
                    batch=batch_chunks[chunk_offset:chunk_offset+BATCH_SIZE]
                    batch_key=hashlib.sha256("|".join(str(x["metadata"]["chunk_id"]) for x in batch).encode()).hexdigest()
                    status["received"]+=len(batch)
                    if checkpoint_done("chunker", run_id, batch_key):
                        status["stored"]+=len(batch)
                        continue
                    status["pending"]+=len(batch)
                    checkpoint("chunker", run_id, batch_key, "in_progress", chunks=len(batch))
                    try:
                        result=post("/index",{"chunks":batch,"parser_digest":new_digest,"run_id":run_id})
                        stored=int(result.get("stored",0))
                        failed=int(result.get("failed",len(batch)-stored))
                        status["stored"]+=stored; status["failed"]+=failed
                        status["pending"]-=len(batch)
                        if failed or stored!=len(batch):
                            raise RuntimeError(f"Embedder acknowledged {stored}/{len(batch)} stored chunks")
                        checkpoint("chunker", run_id, batch_key, "completed", chunks=len(batch))
                    except Exception as exc:
                        if status["pending"]>=len(batch):
                            status["failed"]+=len(batch); status["pending"]-=len(batch)
                        checkpoint("chunker", run_id, batch_key, "failed", chunks=len(batch), error=str(exc))
                        raise RuntimeError(f"Embedder batch failed: {exc}") from exc
                offset+=len(page_data)
        completion=post("/index/complete", {"run_id":run_id})
        checkpoint("chunker", run_id, "__run__", "completed", chunks=corpus_index, files=len(documents))
        chunks=output; files=new_files; digest=new_digest
        status.update({"chunks":len(chunks),"files":len(files),"last_run":datetime.now(timezone.utc).isoformat(),"error":None})
        # The authoritative success condition is exact stored-vs-received equality.
        status["state"]="completed" if status["failed"]==0 and status["stored"]==status["received"] else "completed_with_errors"
        return status
    except Exception as exc:
        status.update({"state":"failed","error":str(exc),"last_run":datetime.now(timezone.utc).isoformat()})
        raise

async def worker():
    await asyncio.sleep(5)
    while True:
        try: await asyncio.to_thread(sync)
        except Exception as exc: status.update({"state":"failed","error":str(exc)})
        await asyncio.sleep(INTERVAL)

@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(worker()); yield; task.cancel(); await asyncio.gather(task,return_exceptions=True)

app=FastAPI(title="RAG Chunker",version="1.2.0",lifespan=lifespan)

@app.get("/health/live")
def live(): return {"status":"ok","service":"chunker"}

def dependency_ready(base_url):
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health/ready", timeout=3) as response:
            return response.status == 200
    except Exception:
        return False


@app.get("/health/ready")
def ready():
    dependencies = {
        "parser": dependency_ready(PARSER_URL),
        "embedder": dependency_ready(EMBEDDER_URL),
        "checkpoint_store": checkpoint_store_ready(),
    }
    if not all(dependencies.values()):
        raise HTTPException(503, detail={
            "status": "not_ready",
            "service": "chunker",
            "dependencies": dependencies,
        })
    return {
        "status": "ready",
        "service": "chunker",
        "dependencies": dependencies,
    }

@app.get("/health/status")
@app.get("/index/status")
def index_status():
    result=dict(status)
    result["checkpoint"]=checkpoint_status("chunker")
    return result

@app.get("/internal/corpus")
def corpus(): return {"chunks":chunks,"files":files,"parser_digest":digest}

@app.post("/index")
def index_now():
    try: return sync()
    except Exception as exc: raise HTTPException(500,detail={"error":str(exc),"status":status})

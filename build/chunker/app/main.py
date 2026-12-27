import asyncio, hashlib, json, os, urllib.parse, urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

PARSER_URL=os.getenv("PARSER_API_URL","http://rag-parser:8000").rstrip("/")
EMBEDDER_URL=os.getenv("EMBEDDER_API_URL","http://rag-embedder:8000").rstrip("/")
INTERVAL=max(15,int(os.getenv("PARSER_SYNC_INTERVAL","60")))
BATCH_SIZE=max(1,int(os.getenv("CHUNK_BATCH_SIZE","100")))
CHUNK_SIZE=int(os.getenv("CHUNK_SIZE","900")); CHUNK_OVERLAP=int(os.getenv("CHUNK_OVERLAP","150"))
chunks=[]; files=[]; digest=None; status={"state":"starting","chunks":0,"files":0,"last_run":None,"error":None}

def get(path):
    with urllib.request.urlopen(PARSER_URL+path,timeout=120) as r: return json.loads(r.read())
def post(path,payload):
    req=urllib.request.Request(EMBEDDER_URL+path,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"},method="POST")
    with urllib.request.urlopen(req,timeout=300) as r: return json.loads(r.read())
def sync():
    global chunks,files,digest
    manifest=get("/documents"); docs=[]; newfiles=[]
    for item in manifest.get("documents",[]):
        newfiles.append(item.get("filename") or item["source_path"])
        offset=0; total=int(item.get("pages",0))
        while offset<total:
            query=urllib.parse.urlencode({"offset":offset,"limit":min(BATCH_SIZE,500)})
            did=urllib.parse.quote(item["id"],safe="")
            page_data=get(f"/documents/{did}/pages?{query}").get("pages",[])
            if not page_data: raise RuntimeError(f"Parser returned no pages for {item.get('filename')} at {offset}")
            docs.extend(Document(page_content=p["page_content"],metadata=p.get("metadata",{})) for p in page_data)
            offset+=len(page_data)
    new_digest=hashlib.sha256(json.dumps({"parser":manifest.get("parser"),"files":[(x.get("source_path"),x.get("sha256")) for x in manifest.get("documents",[])]},sort_keys=True).encode()).hexdigest()
    if new_digest==digest: return
    splitter=RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,chunk_overlap=CHUNK_OVERLAP,separators=["\n## ","\n### ","\n",". "," ",""])
    split=splitter.split_documents(docs); per_file={}; output=[]
    for i,doc in enumerate(split):
        source=doc.metadata.get("source_file","unknown.pdf"); page=int(doc.metadata.get("page",0))
        ci=per_file.get(source,0); per_file[source]=ci+1
        cid=hashlib.sha256(doc.page_content.encode()).hexdigest()[:16]
        doc.metadata.update({"chunk_index":ci,"corpus_index":i,"chunk_id":f"{source}:{page}:{ci}:{cid}"})
        output.append({"page_content":doc.page_content,"metadata":doc.metadata})
    status.update({"state": "indexing", "error": None})
    for offset in range(0, len(output), BATCH_SIZE):
        post("/index", {"chunks": output[offset:offset + BATCH_SIZE], "parser_digest": new_digest})
    chunks=output; files=sorted(set(newfiles)); digest=new_digest
    status.update({"state":"ready","chunks":len(chunks),"files":len(files),"last_run":datetime.now(timezone.utc).isoformat(),"error":None})
async def worker():
    await asyncio.sleep(5)
    while True:
        try: await asyncio.to_thread(sync)
        except Exception as e: status.update({"state":"error","error":str(e)})
        await asyncio.sleep(INTERVAL)
@asynccontextmanager
async def lifespan(app):
    task=asyncio.create_task(worker()); yield; task.cancel(); await asyncio.gather(task,return_exceptions=True)
app=FastAPI(title="RAG Chunker",version="1.0.0",lifespan=lifespan)
@app.get("/health/live")
def live(): return {"status":"ok","service":"chunker"}
@app.get("/health/ready")
def ready():
    if status["state"] not in ("ready",): raise HTTPException(503,detail=status)
    return {"status":"ready","service":"chunker"}
@app.get("/health/status")
def health_status(): return status
@app.get("/internal/corpus")
def corpus(): return {"chunks":chunks,"files":files,"parser_digest":digest}
@app.post("/chunk")
def chunk_now():
    try: sync(); return status
    except Exception as e: raise HTTPException(500,detail=str(e))

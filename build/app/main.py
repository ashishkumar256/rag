import os
import chromadb
import hashlib
from pathlib import Path
from contextlib import asynccontextmanager
import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

PDF_DIR = Path(os.getenv("PDF_DIR", "/data/runbooks"))
CHROMA_HOST = os.getenv("CHROMA_HOST", "chroma")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "eks_runbooks")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

vectorstore: Chroma | None = None
bm25: BM25Retriever | None = None
indexed_chunks: list[Document] = []
indexed_files: dict[str, str] = {}
embeddings = FastEmbedEmbeddings(model_name=EMBED_MODEL)

def create_vectorstore() -> Chroma:
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    return Chroma(
        client=client,
        collection_name=COLLECTION,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"}
    )


def remove_repeated_headers_footers(docs: list[Document]) -> list[Document]:
    """Remove recurring text found at the top or bottom of PDF pages."""
    from collections import Counter, defaultdict
    import math
    import re

    grouped: dict[str, list[Document]] = defaultdict(list)
    for doc in docs:
        grouped[doc.metadata.get("source_path", "unknown")].append(doc)

    cleaned: list[Document] = []
    for pages in grouped.values():
        if len(pages) < 2:
            cleaned.extend(pages)
            continue

        def signature(line: str) -> str:
            line = re.sub(r"\\s+", " ", line).strip().lower()
            return re.sub(r"\\d+", "#", line)

        counts: Counter[str] = Counter()
        for page in pages:
            lines = page.page_content.splitlines()
            nonempty = [i for i, line in enumerate(lines) if line.strip()]
            boundary = nonempty[:3] + nonempty[-3:]
            counts.update({signature(lines[i]) for i in boundary if signature(lines[i])})

        threshold = max(2, math.ceil(len(pages) * 0.5))
        repeated = {line for line, count in counts.items() if count >= threshold}

        for page in pages:
            lines = page.page_content.splitlines()
            nonempty = [i for i, line in enumerate(lines) if line.strip()]
            boundary = set(nonempty[:3] + nonempty[-3:])
            page.page_content = "\\n".join(
                line for i, line in enumerate(lines)
                if not (i in boundary and signature(line) in repeated)
            ).strip()
            cleaned.append(page)

    return cleaned


def load_pdf_documents() -> list[Document]:
    docs: list[Document] = []
    for path in sorted(PDF_DIR.rglob("*.pdf")):
        try:
            for doc in PyPDFLoader(str(path)).load():
                doc.metadata.update({"source_file": path.name, "source_path": str(path)})
                docs.append(doc)
        except Exception as exc:
            print(f"Skipping {path}: {exc}", flush=True)
    return remove_repeated_headers_footers(docs)


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source_file", "unknown.pdf")
        page = chunk.metadata.get("page", 0)
        digest = hashlib.sha256(chunk.page_content.encode()).hexdigest()[:16]
        chunk.metadata["chunk_id"] = f"{source}:{page}:{i}:{digest}"
    return chunks


def index_runbooks() -> dict[str, Any]:
    global bm25, indexed_chunks, indexed_files, vectorstore
    docs = load_pdf_documents()
    if not docs:
        if vectorstore is not None:
            try:
                vectorstore.delete_collection()
            except Exception:
                pass
            vectorstore = create_vectorstore()
        indexed_chunks = []
        indexed_files = {}
        bm25 = None
        return {"files": 0, "pages": 0, "chunks": 0, "message": f"No PDFs found under {PDF_DIR}"}
    chunks = chunk_documents(docs)
    vectorstore = create_vectorstore()
    # Rebuild the collection to remove stale chunks when a PDF changes or disappears.
    vectorstore.delete_collection()
    vectorstore = create_vectorstore()
    ids = [d.metadata["chunk_id"] for d in chunks]
    vectorstore.add_documents(chunks, ids=ids)
    indexed_chunks = chunks
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = max(TOP_K * 3, 15)
    indexed_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PDF_DIR.rglob("*.pdf")}
    return {"files": len(indexed_files), "pages": len(docs), "chunks": len(chunks), "collection": COLLECTION}


def reciprocal_rank_fusion(rankings: list[list[Document]], k: int = 60) -> list[Document]:
    scores: dict[str, float] = {}
    docs_by_id: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            doc_id = doc.metadata.get("chunk_id") or hashlib.sha256(doc.page_content.encode()).hexdigest()
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            docs_by_id[doc_id] = doc
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [docs_by_id[x] for x in ordered]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    file: str
    page: int
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


async def periodic_indexing():
    # git-sync updates the symlink atomically. Re-index when PDF contents change.
    while True:
        try:
            current = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PDF_DIR.rglob("*.pdf")}
            if current and current != indexed_files:
                print("Runbook change detected; rebuilding the index", flush=True)
                index_runbooks()
        except Exception as exc:
            print(f"Periodic indexing failed: {exc}", flush=True)
        await asyncio.sleep(300)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global vectorstore
    vectorstore = create_vectorstore()
    # Wait for the git-sync sidecar to publish its first runbooks symlink.
    for attempt in range(60):
        if any(PDF_DIR.rglob("*.pdf")):
            break
        await asyncio.sleep(2)
    try:
        index_runbooks()
    except Exception as exc:
        print(f"Initial indexing deferred: {exc}", flush=True)
    task = asyncio.create_task(periodic_indexing())
    yield
    task.cancel()


app = FastAPI(title="Runbook RAG API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "pdf_dir": str(PDF_DIR), "indexed_chunks": len(indexed_chunks)}


@app.post("/index")
def index():
    try:
        return index_runbooks()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if vectorstore is None:
        raise HTTPException(status_code=503, detail="Vector store is not ready")
    try:
        semantic = vectorstore.similarity_search(request.question, k=max(request.top_k or TOP_K, TOP_K))
        keyword = bm25.invoke(request.question) if bm25 else []
        retrieved = reciprocal_rank_fusion([semantic, keyword])[: request.top_k or TOP_K]
        if not retrieved:
            raise HTTPException(status_code=404, detail="No matching runbook content found")
        context = "\n\n".join(
            f"[{d.metadata.get('source_file')} page {int(d.metadata.get('page', 0)) + 1}]\n{d.page_content}"
            for d in retrieved
        )
        llm = ChatGroq(model=GROQ_MODEL, temperature=0)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an SRE runbook assistant. Answer only from the supplied context. If the context does not contain the answer, say so. Cite supporting sources inline using [filename, page N]. Never invent commands, settings, or page references."),
            ("human", "Question: {question}\n\nRunbook context:\n{context}")
        ])
        answer = (prompt | llm).invoke({"question": request.question, "context": context}).content
        sources = []
        seen = set()
        for doc in retrieved:
            key = (doc.metadata.get("source_file"), int(doc.metadata.get("page", 0)))
            if key not in seen:
                seen.add(key)
                sources.append(Source(file=key[0] or "unknown.pdf", page=key[1] + 1, excerpt=doc.page_content[:500]))
        return AskResponse(answer=str(answer), sources=sources)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/documents")
def documents():
    return {"pdf_directory": str(PDF_DIR), "files": sorted(indexed_files), "indexed_chunks": len(indexed_chunks)}

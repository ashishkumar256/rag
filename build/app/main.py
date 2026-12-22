import os
import chromadb
import hashlib
from pathlib import Path
from contextlib import asynccontextmanager
import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import fitz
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
PDF_PARSER = os.getenv("PDF_PARSER", "pymupdf4llm").strip().lower()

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


def load_pdf_documents() -> list[Document]:
    """Extract PDF pages with the selected parser, preserving page-level source metadata."""
    supported_parsers = {"pymupdf4llm", "docling", "pymupdf"}
    if PDF_PARSER not in supported_parsers:
        raise ValueError(
            f"Unsupported PDF_PARSER={PDF_PARSER!r}; use one of {sorted(supported_parsers)}"
        )

    docs: list[Document] = []
    header_margin = float(os.getenv("PDF_HEADER_MARGIN", "55"))
    footer_margin = float(os.getenv("PDF_FOOTER_MARGIN", "40"))

    pymupdf4llm = None
    docling_converter = None
    if PDF_PARSER == "pymupdf4llm":
        # Import layout before pymupdf4llm to activate its layout-aware parser.
        import pymupdf.layout  # noqa: F401
        import pymupdf4llm as pymupdf4llm_module
        pymupdf4llm = pymupdf4llm_module
    elif PDF_PARSER == "docling":
        from docling.document_converter import DocumentConverter
        docling_converter = DocumentConverter()

    for path in sorted(PDF_DIR.rglob("*.pdf")):
        try:
            if PDF_PARSER == "docling":
                result = docling_converter.convert(path)
                parsed_document = result.document
                # Docling exports page-by-page; its Markdown export uses the
                # document body and excludes page furniture such as headers/footers.
                for page_number in sorted(parsed_document.pages):
                    text = parsed_document.export_to_markdown(
                        page_no=page_number,
                        image_mode="placeholder"
                    ).strip()
                    if not text:
                        continue
                    docs.append(Document(
                        page_content=text,
                        metadata={
                            "source_file": path.name,
                            "source_path": str(path),
                            "page": int(page_number) - 1
                        }
                    ))
            elif PDF_PARSER == "pymupdf4llm":
                with fitz.open(path) as pdf:
                    # page_chunks=True keeps pages separate for accurate citations.
                    page_chunks = pymupdf4llm.to_text(
                        pdf, header=False, footer=False, page_chunks=True
                    )
                    for page_index, page_chunk in enumerate(page_chunks):
                        text = page_chunk.get("text", "").strip()
                        if not text:
                            continue
                        page_metadata = page_chunk.get("metadata", {})
                        page_number = page_metadata.get(
                            "page_number", page_metadata.get("page", page_index + 1)
                        )
                        docs.append(Document(
                            page_content=text,
                            metadata={
                                "source_file": path.name,
                                "source_path": str(path),
                                "page": int(page_number) - 1
                            }
                        ))
            else:
                # Basic PyMuPDF extraction with fixed margins retained as a
                # lightweight fallback; it does not detect furniture natively.
                with fitz.open(path) as pdf:
                    for page_number, page in enumerate(pdf):
                        page_rect = page.rect
                        content_rect = fitz.Rect(
                            page_rect.x0,
                            page_rect.y0 + header_margin,
                            page_rect.x1,
                            page_rect.y1 - footer_margin
                        )
                        text = page.get_text("text", clip=content_rect, sort=True).strip()
                        if not text:
                            continue
                        docs.append(Document(
                            page_content=text,
                            metadata={
                                "source_file": path.name,
                                "source_path": str(path),
                                "page": page_number
                            }
                        ))
        except Exception as exc:
            print(f"Skipping {path} with parser={PDF_PARSER}: {exc}", flush=True)
    return docs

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
            ("system", "Answer only from the supplied context. Keep answers concise and direct: usually 1 sentence or up to 2 short steps when a procedure is needed. Include only details needed to answer the question; avoid repetition, lengthy explanations, and unnecessary background. Preserve important technical details, commands, warnings, constraints, and inline source citations in the format [filename, page N]. If the context does not contain the answer, say so. Never invent commands, settings, or page references."),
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

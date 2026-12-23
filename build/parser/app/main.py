import asyncio
import hashlib
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

@dataclass
class Document:
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)

PDF_DIR = Path(os.getenv("PDF_DIR", "/data/runbooks"))
BUILT_PDF_PARSER = os.getenv("BUILT_PDF_PARSER", "pymupdf4llm").strip().lower()
PDF_PARSER = os.getenv("PDF_PARSER", BUILT_PDF_PARSER).strip().lower()
HEADER_MARGIN = float(os.getenv("PDF_HEADER_MARGIN", "55"))
FOOTER_MARGIN = float(os.getenv("PDF_FOOTER_MARGIN", "40"))
SCAN_INTERVAL = int(os.getenv("PARSER_SCAN_INTERVAL", "300"))

parsed_pages: list[Document] = []
file_checksums: dict[str, str] = {}
parse_errors: dict[str, str] = {}
last_parse: dict[str, Any] = {}

def validate_parser_configuration() -> None:
    supported = {"pymupdf4llm", "docling", "pymupdf"}
    if BUILT_PDF_PARSER not in supported:
        raise RuntimeError(
            f"Image was built with unsupported BUILT_PDF_PARSER={BUILT_PDF_PARSER!r}"
        )
    if PDF_PARSER not in supported:
        raise RuntimeError(
            f"Unsupported PDF_PARSER={PDF_PARSER!r}; use pymupdf4llm, docling, or pymupdf"
        )
    if PDF_PARSER != BUILT_PDF_PARSER:
        raise RuntimeError(
            f"Runtime PDF_PARSER={PDF_PARSER!r} does not match image parser "
            f"BUILT_PDF_PARSER={BUILT_PDF_PARSER!r}. Build or select a matching image."
        )

def current_files() -> dict[str, str]:
    return {
        str(path.relative_to(PDF_DIR)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(PDF_DIR.rglob("*.pdf"))
    }

def load_pdf_documents() -> tuple[list[Document], dict[str, str]]:
    if PDF_PARSER not in {"pymupdf4llm", "docling", "pymupdf"}:
        raise ValueError(
            f"Unsupported PDF_PARSER={PDF_PARSER!r}; use pymupdf4llm, docling, or pymupdf"
        )

    docs: list[Document] = []
    errors: dict[str, str] = {}
    pymupdf4llm_module = None
    docling_converter = None

    if PDF_PARSER == "pymupdf4llm":
        import pymupdf.layout  # noqa: F401
        import pymupdf4llm
        pymupdf4llm_module = pymupdf4llm
    elif PDF_PARSER == "docling":
        from docling.document_converter import DocumentConverter
        docling_converter = DocumentConverter()

    if PDF_PARSER in {"pymupdf4llm", "pymupdf"}:
        import fitz

    for path in sorted(PDF_DIR.rglob("*.pdf")):
        relative_path = str(path.relative_to(PDF_DIR))
        try:
            if PDF_PARSER == "docling":
                parsed = docling_converter.convert(path).document
                for page_number in sorted(parsed.pages):
                    content = parsed.export_to_markdown(
                        page_no=page_number, image_mode="placeholder"
                    ).strip()
                    if content:
                        docs.append(Document(page_content=content, metadata={
                            "source_file": path.name,
                            "source_path": str(path),
                            "page": int(page_number) - 1,
                        }))
            elif PDF_PARSER == "pymupdf4llm":
                with fitz.open(path) as pdf:
                    pages = pymupdf4llm_module.to_text(
                        pdf, header=False, footer=False, page_chunks=True
                    )
                    for page_index, page_chunk in enumerate(pages):
                        content = page_chunk.get("text", "").strip()
                        if content:
                            metadata = page_chunk.get("metadata", {})
                            page_number = metadata.get(
                                "page_number", metadata.get("page", page_index + 1)
                            )
                            docs.append(Document(page_content=content, metadata={
                                "source_file": path.name,
                                "source_path": str(path),
                                "page": int(page_number) - 1,
                            }))
            else:
                with fitz.open(path) as pdf:
                    for page_number, page in enumerate(pdf):
                        rect = page.rect
                        clip = fitz.Rect(
                            rect.x0, rect.y0 + HEADER_MARGIN,
                            rect.x1, rect.y1 - FOOTER_MARGIN,
                        )
                        content = page.get_text("text", clip=clip, sort=True).strip()
                        if content:
                            docs.append(Document(page_content=content, metadata={
                                "source_file": path.name,
                                "source_path": str(path),
                                "page": page_number,
                            }))
        except Exception as exc:
            errors[relative_path] = str(exc)
            print(f"Skipping {path} with parser={PDF_PARSER}: {exc}", flush=True)
    return docs, errors

def parse_runbooks(force: bool = False) -> dict[str, Any]:
    global parsed_pages, file_checksums, parse_errors, last_parse
    current = current_files()
    if not force and current == file_checksums and parsed_pages:
        return last_parse

    pages, errors = load_pdf_documents()
    parsed_pages = pages
    file_checksums = current
    parse_errors = errors
    last_parse = {
        "parser": PDF_PARSER,
        "files": len(current),
        "pages": len(pages),
        "errors": errors,
    }
    print(f"PDF parsing completed: {last_parse}", flush=True)
    return last_parse

async def periodic_parsing():
    while True:
        try:
            current = await asyncio.to_thread(current_files)
            if current != file_checksums:
                await asyncio.to_thread(parse_runbooks, True)
        except Exception as exc:
            print(f"Periodic PDF parsing failed: {exc}", flush=True)
        await asyncio.sleep(SCAN_INTERVAL)

@asynccontextmanager
async def lifespan(_: FastAPI):
    validate_parser_configuration()
    # git-sync populates the shared pod volume asynchronously after startup.
    for _ in range(60):
        if await asyncio.to_thread(lambda: any(PDF_DIR.rglob("*.pdf"))):
            break
        await asyncio.sleep(2)
    try:
        await asyncio.to_thread(parse_runbooks, True)
    except Exception as exc:
        print(f"Initial parsing deferred: {exc}", flush=True)
    task = asyncio.create_task(periodic_parsing())
    yield
    task.cancel()

app = FastAPI(title="Runbook RAG PDF Parser Service", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "parser",
        "parser": PDF_PARSER,
        "built_parser": BUILT_PDF_PARSER,
        "pdf_dir": str(PDF_DIR),
        "files": len(file_checksums),
        "pages": len(parsed_pages),
        "errors": len(parse_errors),
    }

@app.post("/parse-all")
def parse_all():
    try:
        return parse_runbooks(force=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/internal/corpus")
def corpus():
    return {"pages": [
        {"page_content": page.page_content, "metadata": page.metadata}
        for page in parsed_pages
    ]}

@app.get("/documents")
def documents():
    return {
        "pdf_directory": str(PDF_DIR),
        "parser": PDF_PARSER,
        "files": sorted(file_checksums),
        "pages": len(parsed_pages),
        "errors": parse_errors,
        "last_parse": last_parse,
    }

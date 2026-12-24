import asyncio
import hashlib
import json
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
PARSED_DIR = Path(os.getenv("PARSED_DIR", "/data/parsed"))
MANIFEST_PATH = PARSED_DIR / "manifest.json"
BUILT_PDF_PARSER = os.getenv("BUILT_PDF_PARSER", "pymupdf4llm").strip().lower()
PDF_PARSER = os.getenv("PDF_PARSER", BUILT_PDF_PARSER).strip().lower()
HEADER_MARGIN = float(os.getenv("PDF_HEADER_MARGIN", "55"))
FOOTER_MARGIN = float(os.getenv("PDF_FOOTER_MARGIN", "40"))
SCAN_INTERVAL = int(os.getenv("PARSER_SCAN_INTERVAL", "300"))

file_checksums: dict[str, str] = {}
parse_errors: dict[str, str] = {}
last_parse: dict[str, Any] = {}
page_count = 0

def validate_parser_configuration() -> None:
    supported = {"pymupdf4llm", "docling", "pymupdf"}
    if BUILT_PDF_PARSER not in supported:
        raise RuntimeError(f"Image was built with unsupported BUILT_PDF_PARSER={BUILT_PDF_PARSER!r}")
    if PDF_PARSER not in supported:
        raise RuntimeError(f"Unsupported PDF_PARSER={PDF_PARSER!r}; use pymupdf4llm, docling, or pymupdf")
    if PDF_PARSER != BUILT_PDF_PARSER:
        raise RuntimeError(
            f"Runtime PDF_PARSER={PDF_PARSER!r} does not match image parser "
            f"BUILT_PDF_PARSER={BUILT_PDF_PARSER!r}. Build or select a matching image."
        )

def current_files() -> dict[str, str]:
    checksums = {}
    for path in sorted(PDF_DIR.rglob("*.pdf")):
        relative = str(path.relative_to(PDF_DIR))
        checksums[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return checksums

def load_pdf_documents(path: Path) -> list[Document]:
    docs: list[Document] = []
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

    if PDF_PARSER == "docling":
        parsed = docling_converter.convert(path).document
        for page_number in sorted(parsed.pages):
            content = parsed.export_to_markdown(page_no=page_number, image_mode="placeholder").strip()
            if content:
                docs.append(Document(page_content=content, metadata={
                    "source_file": path.name, "source_path": str(path),
                    "page": int(page_number) - 1,
                }))
    elif PDF_PARSER == "pymupdf4llm":
        import fitz
        with fitz.open(path) as pdf:
            pages = pymupdf4llm_module.to_text(pdf, header=False, footer=False, page_chunks=True)
            for page_index, page_chunk in enumerate(pages):
                content = page_chunk.get("text", "").strip()
                if content:
                    metadata = page_chunk.get("metadata", {})
                    page_number = metadata.get("page_number", metadata.get("page", page_index + 1))
                    docs.append(Document(page_content=content, metadata={
                        "source_file": path.name, "source_path": str(path),
                        "page": int(page_number) - 1,
                    }))
    else:
        import fitz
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
                        "source_file": path.name, "source_path": str(path),
                        "page": page_number,
                    }))
    return docs

def output_name(source: str) -> str:
    safe_name = source.replace("/", "__").replace("\\", "__")
    return f"{safe_name}.jsonl"

def read_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {"parser": PDF_PARSER, "files": {}, "errors": {}}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"parser": PDF_PARSER, "files": {}, "errors": {}}

def write_jsonl_atomic(path: Path, docs: list[Document]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps({
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }, ensure_ascii=False) + "\\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)

def write_manifest_atomic(manifest: dict[str, Any]) -> None:
    temporary = MANIFEST_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, MANIFEST_PATH)

def parse_runbooks(force: bool = False) -> dict[str, Any]:
    global file_checksums, parse_errors, last_parse, page_count
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    current = current_files()
    manifest = read_manifest()
    previous_files = manifest.get("files", {})
    parsed_files: dict[str, Any] = {}
    errors: dict[str, str] = {}
    total_pages = 0

    for source, checksum in current.items():
        previous = previous_files.get(source, {})
        output = PARSED_DIR / previous.get("output", output_name(source))
        if (
            not force and previous.get("sha256") == checksum
            and output.is_file()
        ):
            parsed_files[source] = previous
            total_pages += int(previous.get("pages", 0))
            continue
        try:
            docs = load_pdf_documents(PDF_DIR / source)
            output_name_value = output_name(source)
            output = PARSED_DIR / output_name_value
            write_jsonl_atomic(output, docs)
            parsed_files[source] = {
                "sha256": checksum, "pages": len(docs), "output": output_name_value,
            }
            total_pages += len(docs)
            print(f"Parsed {source}: {len(docs)} pages -> {output}", flush=True)
        except Exception as exc:
            errors[source] = str(exc)
            print(f"Failed parsing {source}: {exc}", flush=True)
            stale_output = PARSED_DIR / output_name(source)
            stale_output.unlink(missing_ok=True)

    # Remove parsed artifacts for PDFs deleted from the source repository.
    for source, previous in previous_files.items():
        if source not in current:
            (PARSED_DIR / previous.get("output", output_name(source))).unlink(missing_ok=True)

    manifest = {
        "parser": PDF_PARSER,
        "files": parsed_files,
        "errors": errors,
    }
    write_manifest_atomic(manifest)
    file_checksums = current
    parse_errors = errors
    page_count = total_pages
    last_parse = {
        "parser": PDF_PARSER, "files": len(current), "pages": total_pages,
        "errors": errors, "parsed_dir": str(PARSED_DIR),
    }
    print(f"PDF parsing completed: {last_parse}", flush=True)
    return last_parse

async def periodic_parsing():
    while True:
        try:
            current = await asyncio.to_thread(current_files)
            manifest = await asyncio.to_thread(read_manifest)
            known = {
                name: item.get("sha256")
                for name, item in manifest.get("files", {}).items()
            }
            if current != known or manifest.get("parser") != PDF_PARSER:
                await asyncio.to_thread(parse_runbooks, False)
        except Exception as exc:
            print(f"Periodic PDF parsing failed: {exc}", flush=True)
        await asyncio.sleep(SCAN_INTERVAL)

@asynccontextmanager
async def lifespan(_: FastAPI):
    global file_checksums, parse_errors, page_count, last_parse
    validate_parser_configuration()
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    for _ in range(60):
        if await asyncio.to_thread(lambda: any(PDF_DIR.rglob("*.pdf"))):
            break
        await asyncio.sleep(2)
    try:
        last_parse = await asyncio.to_thread(parse_runbooks, False)
    except Exception as exc:
        print(f"Initial parsing deferred: {exc}", flush=True)
    task = asyncio.create_task(periodic_parsing())
    yield
    task.cancel()

app = FastAPI(title="Runbook RAG PDF Parser Service", version="2.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {
        "status": "ok", "service": "parser", "parser": PDF_PARSER,
        "built_parser": BUILT_PDF_PARSER, "pdf_dir": str(PDF_DIR),
        "parsed_dir": str(PARSED_DIR), "files": len(file_checksums),
        "pages": page_count, "errors": len(parse_errors),
    }

@app.post("/parse-all")
def parse_all():
    try:
        return parse_runbooks(force=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.get("/internal/corpus")
def corpus():
    pages = []
    manifest = read_manifest()
    for item in manifest.get("files", {}).values():
        path = PARSED_DIR / item["output"]
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            pages.extend(json.loads(line) for line in handle if line.strip())
    return {"pages": pages}

@app.get("/documents")
def documents():
    manifest = read_manifest()
    return {
        "pdf_directory": str(PDF_DIR), "parsed_directory": str(PARSED_DIR),
        "parser": PDF_PARSER, "files": sorted(manifest.get("files", {})),
        "pages": sum(item.get("pages", 0) for item in manifest.get("files", {}).values()),
        "errors": manifest.get("errors", {}), "last_parse": last_parse,
    }

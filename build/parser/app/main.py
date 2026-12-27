import asyncio
import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query

from common.checkpoints import checkpoint, checkpoint_status, checkpoint_store_ready

PDF_PARSER = os.getenv("PDF_PARSER", os.getenv("BUILT_PDF_PARSER", "pymupdf")).strip().lower()
SUPPORTED_PARSERS = {"pymupdf", "pymupdf4llm", "docling"}
if PDF_PARSER not in SUPPORTED_PARSERS:
    raise ValueError(
        f"Unsupported PDF_PARSER={PDF_PARSER!r}; expected one of {sorted(SUPPORTED_PARSERS)}"
    )

PDF_DIR = Path(os.getenv("PDF_DIR", "/data/runbooks"))
PARSED_DIR = Path(os.getenv("PARSED_DIR", "/data/parsed"))
MANIFEST_PATH = PARSED_DIR / "manifest.json"
HEADER_MARGIN = float(os.getenv("PDF_HEADER_MARGIN", "55"))
FOOTER_MARGIN = float(os.getenv("PDF_FOOTER_MARGIN", "40"))
SCAN_INTERVAL = max(30, int(os.getenv("PARSER_SCAN_INTERVAL", "300")))
PAGE_BATCH_DEFAULT = max(1, int(os.getenv("PAGE_BATCH_DEFAULT", "100")))

file_checksums: dict[str, str] = {}
parse_errors: dict[str, str] = {}
last_parse: dict[str, Any] = {}
page_count = 0
parsing_lock = asyncio.Lock()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_files() -> dict[str, str]:
    checksums = {}
    if not PDF_DIR.exists():
        return checksums
    for path in sorted(PDF_DIR.rglob("*.pdf")):
        if path.is_file():
            checksums[str(path.relative_to(PDF_DIR))] = sha256_file(path)
    return checksums


def document_id(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:24]


def output_name(source: str) -> str:
    return f"{document_id(source)}.jsonl"


def read_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return {"parser": PDF_PARSER, "files": {}, "errors": {}}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"parser": PDF_PARSER, "files": {}, "errors": {}}


def write_manifest_atomic(manifest: dict[str, Any]) -> None:
    temporary = MANIFEST_PATH.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, MANIFEST_PATH)


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract page text using the parser selected through PDF_PARSER."""
    if PDF_PARSER == "pymupdf":
        import fitz

        pages = []
        with fitz.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf):
                rect = page.rect
                clip = fitz.Rect(
                    rect.x0,
                    min(rect.y1, rect.y0 + HEADER_MARGIN),
                    rect.x1,
                    max(rect.y0, rect.y1 - FOOTER_MARGIN),
                )
                pages.append((page_index, page.get_text("text", clip=clip, sort=True).strip()))
        return pages

    if PDF_PARSER == "pymupdf4llm":
        import pymupdf4llm

        chunks = pymupdf4llm.to_markdown(
            str(pdf_path),
            page_chunks=True,
            margins=(HEADER_MARGIN, FOOTER_MARGIN, 0, 0),
        )
        return [
            (page_index, str(chunk.get("text", "")).strip())
            for page_index, chunk in enumerate(chunks)
        ]

    if PDF_PARSER == "docling":
        from docling.document_converter import DocumentConverter

        result = DocumentConverter().convert(str(pdf_path))
        document = result.document
        page_total = len(document.pages)
        return [
            (page_index, document.export_to_markdown(page_no=page_index + 1).strip())
            for page_index in range(page_total)
        ]

    raise ValueError(f"Unsupported PDF parser: {PDF_PARSER}")


def parse_pdf_to_jsonl(source: str, checksum: str) -> dict[str, Any]:
    pdf_path = PDF_DIR / source
    output = PARSED_DIR / output_name(source)
    temporary = output.with_suffix(".jsonl.tmp")
    extracted_pages = 0

    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for page_index, content in extract_pdf_pages(pdf_path):
                if not content:
                    continue

                record = {
                    "page_content": content,
                    "metadata": {
                        "source_file": Path(source).name,
                        "source_path": source,
                        "page": page_index,
                    },
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                extracted_pages += 1

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    return {
        "id": document_id(source),
        "sha256": checksum,
        "parser": PDF_PARSER,
        "pages": extracted_pages,
        "output": output.name,
    }

def parse_runbooks(force: bool = False) -> dict[str, Any]:
    global file_checksums, parse_errors, last_parse, page_count

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    current = current_files()
    previous_manifest = read_manifest()
    previous_files = previous_manifest.get("files", {})
    parsed_files: dict[str, Any] = {}
    errors: dict[str, str] = {}
    total_pages = 0
    changed_files = 0

    for source, checksum in current.items():
        previous = previous_files.get(source, {})
        output = PARSED_DIR / previous.get("output", output_name(source))

        if (
            not force
            and previous.get("parser") == PDF_PARSER
            and previous.get("sha256") == checksum
            and output.is_file()
        ):
            parsed_files[source] = previous
            total_pages += int(previous.get("pages", 0))
            continue

        parser_run_id = hashlib.sha256(f"{PDF_PARSER}:{source}:{checksum}".encode()).hexdigest()
        checkpoint("parser", parser_run_id, source, "in_progress", checksum=checksum)
        try:
            result = parse_pdf_to_jsonl(source, checksum)
            checkpoint("parser", parser_run_id, source, "completed", checksum=checksum, pages=result["pages"])
            parsed_files[source] = result
            total_pages += result["pages"]
            changed_files += 1
            print(f"Parsed {source}: {result['pages']} text pages", flush=True)
        except Exception as exc:
            checkpoint("parser", parser_run_id, source, "failed", checksum=checksum, error=str(exc))
            errors[source] = str(exc)
            # Keep the last successfully parsed copy available until a new parse succeeds.
            if previous and output.is_file():
                parsed_files[source] = previous
                total_pages += int(previous.get("pages", 0))
            print(f"Failed parsing {source}: {exc}", flush=True)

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
        "parser": PDF_PARSER,
        "files": len(current),
        "changed_files": changed_files,
        "pages": total_pages,
        "errors": errors,
    }
    print(f"PDF parsing completed: {last_parse}", flush=True)
    return last_parse


async def periodic_parsing() -> None:
    while True:
        current: dict[str, str] = {}
        try:
            current = await asyncio.to_thread(current_files)
            if current:
                manifest = await asyncio.to_thread(read_manifest)
                known = {
                    name: item.get("sha256")
                    for name, item in manifest.get("files", {}).items()
                }
                parser_changed = any(
                    item.get("parser") != PDF_PARSER
                    for item in manifest.get("files", {}).values()
                )
                if current != known or parser_changed or manifest.get("parser") != PDF_PARSER:
                    async with parsing_lock:
                        await asyncio.to_thread(parse_runbooks, False)
        except Exception as exc:
            print(f"Periodic PDF parsing failed: {exc}", flush=True)
        await asyncio.sleep(SCAN_INTERVAL if current else min(SCAN_INTERVAL, 5))


@asynccontextmanager
async def lifespan(_: FastAPI):
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    task = asyncio.create_task(periodic_parsing())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="Runbook RAG PDF Parser Service", version="3.0.0", lifespan=lifespan)


@app.get("/health/live")
def health_live():
    return {"status": "ok", "service": "parser"}


@app.get("/health/ready")
def health_ready():
    if not checkpoint_store_ready():
        raise HTTPException(status_code=503, detail="Valkey checkpoint store is unavailable")
    return {"status": "ready", "service": "parser"}


@app.get("/health/status")
def health_status():
    manifest = read_manifest()
    return {
        "service": "parser",
        "api": "available",
        "parser": PDF_PARSER,
        "files": len(manifest.get("files", {})),
        "pages": sum(item.get("pages", 0) for item in manifest.get("files", {}).values()),
        "parse_errors": manifest.get("errors", {}),
        "last_parse": last_parse,
        "checkpoint": checkpoint_status("parser"),
    }


@app.get("/health")
def health():
    return health_ready()


@app.post("/parse-all")
async def parse_all():
    try:
        async with parsing_lock:
            return await asyncio.to_thread(parse_runbooks, True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/documents")
def documents():
    manifest = read_manifest()
    items = []
    for source, item in sorted(manifest.get("files", {}).items()):
        items.append({
            "id": item.get("id") or document_id(source),
            "filename": Path(source).name,
            "source_path": source,
            "sha256": item.get("sha256"),
            "pages": int(item.get("pages", 0)),
        })
    return {
        "parser": PDF_PARSER,
        "documents": items,
        "total_documents": len(items),
        "total_pages": sum(item["pages"] for item in items),
        "errors": manifest.get("errors", {}),
        "last_parse": last_parse,
    }


@app.get("/documents/{doc_id}/manifest")
def document_manifest(doc_id: str):
    manifest = read_manifest()
    for source, item in manifest.get("files", {}).items():
        if (item.get("id") or document_id(source)) == doc_id:
            return {
                "id": doc_id,
                "filename": Path(source).name,
                "source_path": source,
                "sha256": item.get("sha256"),
                "pages": int(item.get("pages", 0)),
                "parser": item.get("parser", manifest.get("parser", PDF_PARSER)),
            }
    raise HTTPException(status_code=404, detail="Document not found")


@app.get("/documents/{doc_id}/pages")
def document_pages(
    doc_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(PAGE_BATCH_DEFAULT, ge=1, le=500),
):
    manifest = read_manifest()
    selected = None
    for source, item in manifest.get("files", {}).items():
        if (item.get("id") or document_id(source)) == doc_id:
            selected = (source, item)
            break

    if selected is None:
        raise HTTPException(status_code=404, detail="Document not found")

    source, item = selected
    output_name_value = item.get("output", output_name(source))
    if Path(output_name_value).name != output_name_value:
        raise HTTPException(status_code=500, detail="Invalid parsed output path")
    output = PARSED_DIR / output_name_value
    if not output.is_file():
        raise HTTPException(status_code=503, detail="Parsed output is unavailable")

    pages = []
    with output.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            if line_number < offset:
                continue
            if len(pages) >= limit:
                break
            if line.strip():
                pages.append(json.loads(line))

    total = int(item.get("pages", 0))
    return {
        "document_id": doc_id,
        "filename": Path(source).name,
        "offset": offset,
        "limit": limit,
        "total_pages": total,
        "pages": pages,
        "next_offset": offset + len(pages) if offset + len(pages) < total else None,
    }

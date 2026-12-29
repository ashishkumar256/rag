"""Collect answers and retrieved contexts from the existing retrieval API."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not row.get("question") or not row.get("reference"):
            raise ValueError(f"{path}:{line_number}: each row requires question and reference")
        rows.append(row)
    if not rows:
        raise ValueError(f"No evaluation questions found in {path}")
    return rows


def ask(api_url: str, question: str, top_k: int, timeout: int) -> dict:
    payload = json.dumps({
        "question": question,
        "top_k": top_k,
        "include_chunks": True,
    }).encode("utf-8")
    request = Request(
        f"{api_url.rstrip('/')}/ask",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"RAG API returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach RAG API at {api_url}: {exc}") from exc

    answer = result.get("answer")
    sources = result.get("sources", [])
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("RAG API response does not contain a non-empty answer")
    if not isinstance(sources, list):
        raise RuntimeError("RAG API response 'sources' field must be a list")

    contexts = []
    normalized_sources = []
    for source in sources:
        text = source.get("text", "")
        if text:
            contexts.append(text)
        normalized_sources.append({
            "file": source.get("file"),
            "page_index": source.get("page_index"),
            "chunk_index": source.get("chunk_index"),
            "corpus_index": source.get("corpus_index"),
            "vector_score": source.get("vector_score"),
            "bm25_score": source.get("bm25_score"),
            "rrf_score": source.get("rrf_score"),
            "reranker_score": source.get("reranker_score"),
            "text": text,
        })
    return {
        "response": answer,
        "retrieved_contexts": contexts,
        "retrieved_sources": normalized_sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect RAG responses for Ragas evaluation")
    parser.add_argument("--api-url", default="http://localhost:30800")
    parser.add_argument("--dataset", type=Path,
                        default=Path(__file__).parent / "dataset/eks_questions.jsonl")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "runs/latest.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    questions = read_jsonl(args.dataset)
    records = []
    for index, item in enumerate(questions, 1):
        print(f"[{index}/{len(questions)}] {item['question']}", flush=True)
        result = ask(args.api_url, item["question"], args.top_k, args.timeout)
        records.append({
            "user_input": item["question"],
            "reference": item["reference"],
            "expected_sources": item.get("expected_sources", []),
            **result,
        })
        time.sleep(0.1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Collected {len(records)} responses -> {args.output}")


if __name__ == "__main__":
    main()

"""Score collected RAG responses with the Ragas collections API."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    FactualCorrectness,
)


def read_records(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        required = ("user_input", "response", "retrieved_contexts", "reference")
        missing = [key for key in required if key not in record]
        if missing:
            raise ValueError(f"{path}:{line_number}: missing fields: {', '.join(missing)}")
        records.append(record)
    if not records:
        raise ValueError(f"No collected records found in {path}")
    return records


def evaluate_sources(expected_sources: list[dict], retrieved_sources: list[dict]) -> dict:
    """Compare retrieved PDF pages with the manually reviewed expected PDF pages."""
    expected = {
        (item.get("file"), item.get("page_index"))
        for item in expected_sources
        if item.get("file") is not None and item.get("page_index") is not None
    }
    retrieved = [
        (item.get("file"), item.get("page_index"))
        for item in retrieved_sources
    ]

    if not expected:
        return {
            "source_hit_at_k": None,
            "source_precision_at_k": None,
            "source_recall_at_k": None,
            "source_matches": [],
        }

    matched = [source in expected for source in retrieved]
    unique_retrieved = set(retrieved)
    matching_unique = unique_retrieved & expected
    return {
        "source_hit_at_k": int(bool(matching_unique)),
        "source_precision_at_k": (
            sum(matched) / len(retrieved) if retrieved else 0.0
        ),
        "source_recall_at_k": len(matching_unique) / len(expected),
        "source_matches": [
            {
                "rank": rank,
                "file": source.get("file"),
                "page_index": source.get("page_index"),
                "matches_expected": (
                    (source.get("file"), source.get("page_index")) in expected
                ),
            }
            for rank, source in enumerate(retrieved_sources, 1)
        ],
    }


def collect_if_missing(args: argparse.Namespace) -> None:
    if args.input.is_file():
        return

    runner = Path(__file__).with_name("runner.py")
    command = [
        sys.executable, str(runner),
        "--api-url", args.api_url,
        "--output", str(args.input),
        "--top-k", str(args.top_k),
        "--timeout", str(args.timeout),
    ]
    print(f"Collected run not found: {args.input}", flush=True)
    print("Running the RAG response collector first...", flush=True)
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "RAG response collection failed. Check rag-search availability and retry."
        ) from exc


async def main_async(args: argparse.Namespace) -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is required for the Ragas evaluator LLM")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
    )
    judge_llm = llm_factory(
        os.getenv("RAGAS_MODEL", "openai/gpt-oss-120b"),
        client=client,
    )

    metrics = {
        "faithfulness": Faithfulness(llm=judge_llm),
        "context_precision": ContextPrecision(llm=judge_llm),
        "context_recall": ContextRecall(llm=judge_llm),
        "factual_correctness": FactualCorrectness(llm=judge_llm),
    }

    records = read_records(args.input)
    results = []
    for index, record in enumerate(records, 1):
        print(f"[{index}/{len(records)}] Scoring: {record['user_input']}", flush=True)
        retrieved_sources = record.get("retrieved_sources", [])
        source_metrics = evaluate_sources(
            record.get("expected_sources", []),
            retrieved_sources,
        )
        row = {
            "user_input": record["user_input"],
            "response": record["response"],
            "reference": record["reference"],
            "retrieved_sources": retrieved_sources,
            "expected_sources": record.get("expected_sources", []),
            **source_metrics,
        }
        metric_inputs = {
            "faithfulness": {
                "user_input": record["user_input"],
                "response": record["response"],
                "retrieved_contexts": record["retrieved_contexts"],
            },
            "context_precision": {
                "user_input": record["user_input"],
                "reference": record["reference"],
                "retrieved_contexts": record["retrieved_contexts"],
            },
            "context_recall": {
                "user_input": record["user_input"],
                "reference": record["reference"],
                "retrieved_contexts": record["retrieved_contexts"],
            },
            "factual_correctness": {
                "response": record["response"],
                "reference": record["reference"],
            },
        }
        for name, metric in metrics.items():
            try:
                score = await metric.ascore(**metric_inputs[name])
                row[name] = score.value
                row[f"{name}_reason"] = score.reason
            except Exception as exc:
                row[name] = None
                row[f"{name}_error"] = str(exc)
                print(f"  {name} failed: {exc}", flush=True)
        results.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "user_input", "response", "reference",
        "faithfulness", "context_precision", "context_recall", "factual_correctness",
        "faithfulness_reason", "context_precision_reason",
        "context_recall_reason", "factual_correctness_reason",
        "faithfulness_error", "context_precision_error",
        "context_recall_error", "factual_correctness_error",
        "source_hit_at_k", "source_precision_at_k", "source_recall_at_k",
        "expected_sources", "source_matches", "retrieved_sources",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            row["expected_sources"] = json.dumps(row["expected_sources"], ensure_ascii=False)
            row["source_matches"] = json.dumps(row["source_matches"], ensure_ascii=False)
            row["retrieved_sources"] = json.dumps(row["retrieved_sources"], ensure_ascii=False)
            writer.writerow(row)

    print(f"Evaluation report written to {args.output}")
    for name in metrics:
        values = [row[name] for row in results if isinstance(row.get(name), (int, float))]
        average = sum(values) / len(values) if values else None
        print(f"{name}: {average:.4f}" if average is not None else f"{name}: no scores")
    for name in ("source_hit_at_k", "source_precision_at_k", "source_recall_at_k"):
        values = [row[name] for row in results if isinstance(row.get(name), (int, float))]
        average = sum(values) / len(values) if values else None
        print(f"{name}: {average:.4f}" if average is not None else f"{name}: no expected sources")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate collected RAG responses with Ragas")
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).parent / "runs/latest.jsonl")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "reports/latest.csv")
    parser.add_argument("--api-url", default="http://localhost:30802",
                        help="rag-search API URL used only when the input file is missing")
    parser.add_argument("--top-k", type=int, default=5,
                        help="number of retrieved chunks when collecting a new run")
    parser.add_argument("--timeout", type=int, default=120,
                        help="RAG API request timeout in seconds")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    collect_if_missing(args)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

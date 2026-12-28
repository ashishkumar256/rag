"""Score collected RAG responses and write a jq-friendly JSON report."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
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

METRIC_NAMES = (
    "faithfulness",
    "context_precision",
    "context_recall",
    "factual_correctness",
    "source_hit_at_k",
    "source_precision_at_k",
    "source_recall_at_k",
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


def annotate_sources(expected_sources: list[dict], retrieved_sources: list[dict]) -> list[dict]:
    """Keep rank, match flag, scores and chunk text together in one object."""
    expected = {
        (item.get("file"), item.get("page_index"))
        for item in expected_sources
        if item.get("file") is not None and item.get("page_index") is not None
    }
    annotated = []
    for rank, source in enumerate(retrieved_sources, 1):
        annotated.append({
            "rank": rank,
            "matches_expected": (
                (source.get("file"), source.get("page_index")) in expected
                if expected else None
            ),
            **source,
        })
    return annotated


def evaluate_sources(expected_sources: list[dict], retrieved_sources: list[dict]) -> dict:
    expected = {
        (item.get("file"), item.get("page_index"))
        for item in expected_sources
        if item.get("file") is not None and item.get("page_index") is not None
    }
    if not expected:
        return {
            "source_hit_at_k": None,
            "source_precision_at_k": None,
            "source_recall_at_k": None,
        }

    matches = [
        (item.get("file"), item.get("page_index")) in expected
        for item in retrieved_sources
    ]
    unique_retrieved = {
        (item.get("file"), item.get("page_index"))
        for item in retrieved_sources
    }
    matching_unique = unique_retrieved & expected
    return {
        "source_hit_at_k": int(bool(matching_unique)),
        "source_precision_at_k": sum(matches) / len(matches) if matches else 0.0,
        "source_recall_at_k": len(matching_unique) / len(expected),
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
            "RAG response collection failed. Check retrieval service availability and retry."
        ) from exc


def clean_answer(answer: str) -> str:
    """Normalize awkward Unicode spacing and remove duplicate citation rendering."""
    answer = answer.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")
    answer = re.sub(r"\s*【[^】]*】", "", answer)
    answer = re.sub(r"[ \t]+", " ", answer)
    return answer.strip()


def main_async(args: argparse.Namespace) -> None:
    return asyncio.run(_main_async(args))


async def _main_async(args: argparse.Namespace) -> None:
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
        expected_sources = record.get("expected_sources", [])
        retrieved_sources = record.get("retrieved_sources", [])
        row = {
            "question_number": index,
            "question": record["user_input"],
            "generated_answer": clean_answer(record["response"]),
            "expected_answer": record["reference"],
            "expected_sources": expected_sources,
            "retrieved_chunks": annotate_sources(expected_sources, retrieved_sources),
            "scores": evaluate_sources(expected_sources, retrieved_sources),
            "metric_explanations": {},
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
                row["scores"][name] = score.value
                if score.reason:
                    row["metric_explanations"][name] = score.reason
            except Exception as exc:
                row["scores"][name] = None
                row["metric_explanations"][name] = f"Evaluation failed: {exc}"
                print(f"  {name} failed: {exc}", flush=True)
        results.append(row)

    # Average only numeric values; None means that a metric was not evaluated.
    averages = {}
    for name in METRIC_NAMES:
        values = [
            row["scores"].get(name)
            for row in results
            if isinstance(row["scores"].get(name), (int, float))
        ]
        averages[name] = sum(values) / len(values) if values else None

    report = {
        "questions_evaluated": len(results),
        "overall_average_scores": averages,
        "questions": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"JSON evaluation report written to {args.output}")
    for name, average in averages.items():
        print(f"{name}: {average:.4f}" if average is not None else f"{name}: no scores")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate collected RAG responses with Ragas")
    parser.add_argument(
        "--input", type=Path,
        default=Path(__file__).parent / "runs/latest.jsonl",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).parent / "reports/latest_report.json",
    )
    parser.add_argument("--api-url", default="http://localhost:30800")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    collect_if_missing(args)
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()

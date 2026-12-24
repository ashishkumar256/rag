"""Score collected RAG responses with the Ragas collections API."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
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
        row = {
            "user_input": record["user_input"],
            "response": record["response"],
            "reference": record["reference"],
            "retrieved_sources": record.get("retrieved_sources", []),
        }
        metric_inputs = {
            "user_input": record["user_input"],
            "response": record["response"],
            "retrieved_contexts": record["retrieved_contexts"],
            "reference": record["reference"],
        }
        for name, metric in metrics.items():
            try:
                score = await metric.ascore(**metric_inputs)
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
        "retrieved_sources",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            row["retrieved_sources"] = json.dumps(row["retrieved_sources"], ensure_ascii=False)
            writer.writerow(row)

    print(f"Evaluation report written to {args.output}")
    for name in metrics:
        values = [row[name] for row in results if isinstance(row.get(name), (int, float))]
        average = sum(values) / len(values) if values else None
        print(f"{name}: {average:.4f}" if average is not None else f"{name}: no scores")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate collected RAG responses with Ragas")
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).parent / "runs/latest.jsonl")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "reports/latest.csv")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

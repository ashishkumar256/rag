"""Score collected RAG responses and write a readable Markdown report."""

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
    """Put rank and expected-source match beside the retrieved chunk it describes."""
    expected = {
        (item.get("file"), item.get("page_index"))
        for item in expected_sources
        if item.get("file") is not None and item.get("page_index") is not None
    }
    annotated = []
    for rank, source in enumerate(retrieved_sources, 1):
        annotated.append({
            "rank": rank,
            **source,
            "matches_expected": (
                (source.get("file"), source.get("page_index")) in expected
                if expected else None
            ),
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
            "RAG response collection failed. Check rag-search availability and retry."
        ) from exc


def clean_answer(answer: str) -> str:
    """Normalize awkward Unicode spacing and remove duplicate rendered citation."""
    answer = answer.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ")
    # Keep the readable [file, page N] citation and drop its duplicated 【...】 form.
    answer = re.sub(r"\s*【[^】]*】", "", answer)
    answer = re.sub(r"[ \t]+", " ", answer)
    return answer.strip()


def display_score(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "N/A"


def render_report(results: list[dict]) -> str:
    lines = [
        "# RAG Evaluation Report",
        "",
        f"**Questions evaluated:** {len(results)}",
        "",
        "Each retrieved result below is shown as one complete record. Its rank, source-match status, scores and chunk text stay together.",
        "",
        "## Overall scores",
        "",
        "| Metric | Average |",
        "|---|---:|",
    ]
    for name in METRIC_NAMES:
        values = [row.get(name) for row in results if isinstance(row.get(name), (int, float))]
        average = sum(values) / len(values) if values else None
        lines.append(f"| {name} | {display_score(average)} |")
    lines.extend(["", "---", ""])

    for index, row in enumerate(results, 1):
        lines.extend([
            f"## Question {index}",
            "",
            "**Question**",
            "",
            row["user_input"],
            "",
            "**Generated answer**",
            "",
            clean_answer(row["response"]),
            "",
            "**Expected answer**",
            "",
            row["reference"],
            "",
            "**Expected source location(s)**",
            "",
        ])
        expected = row.get("expected_sources", [])
        if expected:
            for source in expected:
                lines.append(
                    f"- {source.get('file', 'Unknown file')} — page_index "
                    f"{source.get('page_index', 'N/A')}"
                )
        else:
            lines.append("- None specified (source metrics are not evaluated for this question).")

        lines.extend([
            "",
            "**Evaluation scores**",
            "",
            "| Metric | Score |",
            "|---|---:|",
        ])
        for name in METRIC_NAMES:
            lines.append(f"| {name} | {display_score(row.get(name))} |")

        for name in ("faithfulness", "context_precision", "context_recall", "factual_correctness"):
            reason = row.get(f"{name}_reason")
            error = row.get(f"{name}_error")
            if reason:
                lines.extend(["", f"**{name} explanation**", "", str(reason)])
            elif error:
                lines.extend(["", f"**{name} error**", "", f"`{error}`"])

        lines.extend(["", "**Retrieved chunks (ranked)**", ""])
        chunks = row.get("retrieved_sources", [])
        if not chunks:
            lines.append("No retrieved chunks were recorded.")
        for chunk in chunks:
            match = chunk.get("matches_expected")
            if match is True:
                match_label = "YES — expected PDF and page"
            elif match is False:
                match_label = "NO — different PDF or page"
            else:
                match_label = "NOT EVALUATED — no expected source supplied"
            lines.extend([
                f"### Rank {chunk.get('rank')} — {match_label}",
                "",
                f"- **PDF:** {chunk.get('file', 'N/A')}",
                f"- **Page index:** {chunk.get('page_index', 'N/A')}",
                f"- **Chunk index:** {chunk.get('chunk_index', 'N/A')}",
                f"- **Corpus index:** {chunk.get('corpus_index', 'N/A')}",
                f"- **Vector score:** {display_score(chunk.get('vector_score'))}",
                f"- **BM25 score:** {display_score(chunk.get('bm25_score'))}",
                f"- **RRF score:** {display_score(chunk.get('rrf_score'))}",
                "",
                "**Chunk text**",
                "",
                "~~~text",
                (chunk.get("text") or "").strip(),
                "~~~",
                "",
            ])
        lines.extend(["---", ""])

    return "\n".join(lines).rstrip() + "\n"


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
        expected_sources = record.get("expected_sources", [])
        retrieved_sources = record.get("retrieved_sources", [])
        row = {
            "user_input": record["user_input"],
            "response": record["response"],
            "reference": record["reference"],
            "expected_sources": expected_sources,
            "retrieved_sources": annotate_sources(expected_sources, retrieved_sources),
            **evaluate_sources(expected_sources, retrieved_sources),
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
    args.output.write_text(render_report(results), encoding="utf-8")
    print(f"Readable evaluation report written to {args.output}")
    for name in METRIC_NAMES:
        values = [row.get(name) for row in results if isinstance(row.get(name), (int, float))]
        average = sum(values) / len(values) if values else None
        print(f"{name}: {average:.4f}" if average is not None else f"{name}: no scores")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate collected RAG responses with Ragas")
    parser.add_argument("--input", type=Path,
                        default=Path(__file__).parent / "runs/latest.jsonl")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "reports/latest.md")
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

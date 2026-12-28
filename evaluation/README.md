# RAG Evaluation

Standalone evaluation tooling for the Runbook RAG API. It does not add dependencies to or modify the parser, chunker, embedder, distiller, or retrieval services.

## Workflow

1. Maintain manually verified questions, reference answers, and expected PDF locations in `dataset/eks_questions.jsonl`.
2. Collect answers and retrieved contexts from the **retrieval** API (`/ask`).
3. Score the collected responses with Ragas.
4. Inspect the per-question JSON report, including retrieved chunks, rank, source matches, metric scores, and explanations.

## Dataset format

One JSON object per line:

~~~json
{
  "question": "How many max replicas are allowed for non-prod EKS clusters?",
  "reference": "The maximum allowed replicas for non-production workloads is 1.",
  "expected_sources": [
    {
      "file": "10_AWS_EKS_Best_Practices.pdf",
      "page_index": 5
    }
  ]
}
~~~

- `question`: question sent to the RAG API.
- `reference`: manually verified reference answer used by Ragas.
- `expected_sources`: optional expected PDF locations used for separate deterministic source-location metrics. These are not passed to Ragas.

The page index is zero-based: `page_index: 5` means the sixth PDF page. Do not treat automatically generated answers as ground truth. Expand the starter dataset with manually reviewed answerable, multi-document, numeric, paraphrased, and unanswerable questions.

## Install

Run commands from this `evaluation/` directory. Python 3.11 is recommended.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
~~~

## NodePort reference

The evaluation client must call **retrieval**, not the parser, chunker, or embedder.

| Workload | NodePort | Purpose |
|---|---:|---|
| retrieval | `30800` | Ask questions and retrieve sources (evaluation target) |
| rag-parser | `30801` | PDF sync and extraction |
| rag-chunker | `30802` | Text chunking and indexing orchestration |
| rag-embedder | `30803` | Embedding and vector-store indexing |
| rag-distiller | `30804` | Reranking |

The scripts default to `http://localhost:30800`. If your cluster is exposed on another host, pass that address with `--api-url`.

## Collect responses

The RAG retrieval API must be reachable at `http://localhost:30800`.

~~~bash
python runner.py
~~~

Optional arguments:

~~~bash
python runner.py --api-url http://localhost:30800 --top-k 5
~~~

By default, the dataset is read from `dataset/eks_questions.jsonl` and the collected run is written to `runs/latest.jsonl`. The output directory is created automatically.

The collector stores the answer, retrieved text contexts, and source metadata including file, page_index, chunk_index, corpus_index, and available retrieval scores.

## Score with Ragas

The evaluator uses Groq's OpenAI-compatible API for the judge LLM. Set the API key in your shell; do not commit it to the repository.

~~~bash
export GROQ_API_KEY="your-groq-api-key"
# Optional:
export RAGAS_MODEL="openai/gpt-oss-120b"

python score.py
~~~

By default, the scorer reads `runs/latest.jsonl` and writes the jq-friendly JSON report to `reports/latest_report.json`.

**Automatic collection:** if `runs/latest.jsonl` does not exist, `score.py` first invokes `runner.py` using the same default retrieval URL (`http://localhost:30800`), then starts Ragas scoring. The retrieval API must be reachable.

To customize collection when the run file is missing:

~~~bash
python score.py --api-url http://localhost:30800 --top-k 5 --timeout 120
~~~

If `runs/latest.jsonl` already exists, `score.py` scores that existing run; it does not silently refresh it. Run `python runner.py` first when you want to collect fresh answers.

## Metrics

| Metric | What it measures |
|---|---|
| Faithfulness | Whether answer claims are supported by retrieved contexts |
| Context Precision | Whether relevant contexts are ranked ahead of irrelevant contexts |
| Context Recall | Whether retrieved contexts cover the reference answer |
| Factual Correctness | Whether the generated answer agrees with the reference answer |
| source_hit_at_k | 1 if at least one expected PDF page was retrieved; otherwise 0 |
| source_precision_at_k | Fraction of retrieved chunks whose PDF and page match an expected source |
| source_recall_at_k | Fraction of expected PDF pages that were retrieved |

The first four are LLM-judge estimates, not deterministic truth. Context Precision is rank-sensitive; it does not mean every retrieved chunk is relevant. The source-location metrics are deterministic comparisons of exact PDF filename plus zero-based page_index. They validate source locations, not semantic relevance of every chunk.

The JSON report keeps each retrieved chunk together with its rank, `matches_expected`, source metadata, and retrieval scores. It also includes per-metric explanations where available and overall averages. Inspect low-scoring cases manually.

## Important limitations

- The starter dataset is small. Build a manually reviewed 50–100 question benchmark before drawing conclusions.
- The runner evaluates answers and contexts returned by the existing `/ask` endpoint; it does not call parser or indexing endpoints directly.
- Source-location metrics are separate from Ragas and compare exact returned file and page_index values with `expected_sources`.
- Unanswerable questions need a clear expected-abstention policy. Review their reference-based scores separately.
- The Ragas judge uses Groq, so evaluation consumes API quota and may be rate-limited.

## References

- Ragas documentation: https://docs.ragas.io/
- Ragas v0.4 migration guide: https://docs.ragas.io/en/stable/howtos/migrations/migrate_from_v03_to_v04/

# RAG Evaluation

Standalone evaluation tooling for the Runbook RAG API. It does not add dependencies to or modify the parser, ingestion, or search services.

## Workflow

1. Maintain manually verified questions and reference answers in the dataset/eks_questions.jsonl file.
2. Collect the current RAG answer and retrieved contexts from rag-search /ask.
3. Score the collected records with Ragas.
4. Inspect per-question scores and retrieved source metadata in the CSV report.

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

- question: question sent to the RAG API.
- reference: manually verified reference answer. Ragas uses this for retrieval and factual-correctness evaluation.
- expected_sources: optional expected source locations. Used by the scorer for separate, deterministic source-location metrics; it is not passed to Ragas.

Do not treat automatically generated answers as ground truth. Expand the starter dataset with manually reviewed questions, answers, and source locations. Include answerable, multi-document, numeric, paraphrased, and unanswerable questions.

## Install

Run all commands from this `evaluation/` directory. Use a Python virtual environment. Python 3.11 is recommended.

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
~~~

## Collect responses

The RAG search API must be reachable. The collector defaults to the umbrella chart's search NodePort, `http://localhost:30802`. Run from the `evaluation/` directory:

~~~bash
python runner.py
~~~

Optional arguments:

~~~bash
python runner.py --api-url http://localhost:30802 --top-k 5
~~~

By default, the dataset is read from `dataset/eks_questions.jsonl` and the collected run is written to `runs/latest.jsonl`. The output directory is created automatically.

The collector stores the full retrieved text and source metadata (file, page_index, chunk_index, corpus_index, and retrieval scores). Keep run files with experiment results so later configurations can be compared.

## Score with Ragas

The evaluator uses Groq's OpenAI-compatible API for the judge LLM. Set the API key in the shell; do not commit it to the repository.

~~~bash
export GROQ_API_KEY="your-groq-api-key"
# Optional:
export RAGAS_MODEL="openai/gpt-oss-120b"

python score.py
~~~

By default, the scorer reads `runs/latest.jsonl` and writes `reports/latest.csv`. Both paths are relative to this evaluation directory. The report directory is created automatically.

**Automatic collection:** if `runs/latest.jsonl` does not exist, `score.py` first runs `runner.py` against `http://localhost:30802` (top-k 5), then starts Ragas scoring. The RAG API must be reachable. You can still run `python runner.py` separately to refresh the collected responses before scoring.

To customize collection when the run file is missing:

~~~bash
python score.py --api-url http://localhost:30802 --top-k 5 --timeout 120
~~~

The initial metrics are:

| Metric | What it measures |
|---|---|
| Faithfulness | Whether answer claims are supported by retrieved contexts |
| Context Precision | Whether relevant contexts are ranked ahead of irrelevant contexts |
| Context Recall | Whether retrieved contexts cover the reference answer |
| Factual Correctness | Whether the generated answer agrees with the reference answer |

These are LLM-judge estimates, not deterministic truth. In particular, Context Precision is rank-sensitive: a relevant chunk ranked first can produce a high score even when irrelevant chunks follow it. It does not mean every retrieved chunk is relevant.

The CSV also includes deterministic source-location checks when expected_sources are provided:

| Field | Meaning |
|---|---|
| source_hit_at_k | 1 if at least one expected PDF page was retrieved; otherwise 0 |
| source_precision_at_k | Fraction of retrieved chunks whose PDF and page match an expected source |
| source_recall_at_k | Fraction of expected PDF pages that were retrieved |
| source_matches | Per-result rank, PDF, page_index, and whether it matched an expected source |

These checks compare exact PDF filename + zero-based page_index. They validate source locations, not whether every passage is semantically useful. Review low-scoring cases manually.

## Important limitations

- The starter dataset contains one example only. Build a manually reviewed 50–100 question benchmark before drawing conclusions.
- The initial runner evaluates the answer and contexts returned by the existing /ask endpoint; it does not call parser or ingestion directly.
- Source-location metrics are separate from Ragas and compare exact returned file and page_index values with expected_sources. They do not assess semantic relevance of each chunk.
- Unanswerable questions need a clear expected abstention policy. Include them in the dataset, but review their scores separately because reference-based retrieval metrics assume a reference answer.
- The Ragas judge uses Groq, so evaluation consumes API quota and may be rate-limited.

## References

- Ragas documentation: https://docs.ragas.io/
- Ragas v0.4 migration guide: https://docs.ragas.io/en/stable/howtos/migrations/migrate_from_v03_to_v04/

# RAG application services

The application source is shared, but it is deployed as two independent services with separate Docker images and Helm charts.

## rag-ingestion

- Runs the Git-sync sidecar and watches the runbook directory.
- Parses PDFs using Docling, PyMuPDF4LLM, or PyMuPDF.
- Splits pages into chunks and generates document embeddings.
- Writes chunks and source metadata to ChromaDB or Qdrant.
- Exposes `POST /index`, `GET /documents`, `GET /health`, and internal `GET /internal/corpus`.
- Helm chart: `charts/rag-ingestion`.

## rag-search

- Does not mount or parse the PDF repository.
- Loads indexed chunk text and metadata from rag-ingestion.
- Builds and refreshes the BM25 keyword index in its own process.
- Performs query embedding, semantic search, BM25 retrieval, and reciprocal-rank fusion.
- Calls Groq to generate grounded answers.
- Exposes `POST /ask`, `GET /documents`, and `GET /health`.
- Helm chart: `charts/rag-search`.

Keep the ingestion Service private to the Kubernetes cluster. Do not expose `/internal/corpus` publicly.

## Build images

Ingestion image (full dependencies, including PDF parsers):

```bash
docker build -f build/Dockerfile \
  --build-arg REQUIREMENTS_FILE=requirements.txt \
  -t rag-ingestion:local ./build
```

Search image (excludes PDF parser dependencies):

```bash
docker build -f build/Dockerfile \
  --build-arg REQUIREMENTS_FILE=requirements-search.txt \
  -t rag-search:local ./build
```

## Shared configuration

Both services must use the same `RAG_FRAMEWORK`, `VECTOR_STORE`, `EMBED_MODEL`, embedding dimension, and collection name. The search service also needs `GROQ_API_KEY`. The ingestion service needs `PDF_PARSER`, `PDF_DIR`, and Git-sync configuration.

The default embedding model is `BAAI/bge-small-en-v1.5` (384 dimensions). The vector database is shared by both services.

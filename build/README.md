# RAG application services

The application source is shared, but it is deployed as two independent services with separate Dockerfiles, dependency manifests, images, and Helm charts.

## rag-ingestion

- Runs the Git-sync sidecar and watches the runbook directory.
- Parses PDFs using Docling, PyMuPDF4LLM, or PyMuPDF.
- Splits pages into chunks, generates document embeddings, and writes to ChromaDB or Qdrant.
- Exposes `POST /index`, `GET /documents`, `GET /health`, and internal `GET /internal/corpus`.
- Dockerfile: `Dockerfile.ingestion`.
- Dependencies: `requirements-ingestion.txt`.

## rag-search

- Does not mount or parse the PDF repository.
- Loads indexed chunk text and metadata from rag-ingestion.
- Builds and refreshes the BM25 keyword index in its own process.
- Performs query embedding, semantic search, BM25 retrieval, reciprocal-rank fusion, and Groq answer generation.
- Exposes `POST /ask`, `GET /documents`, and `GET /health`.
- Dockerfile: `Dockerfile.search`.
- Dependencies: `requirements-search.txt`.

Keep the ingestion Service private to the Kubernetes cluster. Do not expose `/internal/corpus` publicly.

## Build images

Run these commands from the repository root:

```bash
docker build -f build/Dockerfile.ingestion \
  -t rag-ingestion:local ./build

docker build -f build/Dockerfile.search \
  -t rag-search:local ./build
```

The search image excludes the PDF parser dependencies and unnecessary PDF-related runtime libraries. Both images use multi-stage builds and run as non-root UID 10001.

## Shared configuration

Both services must use the same `RAG_FRAMEWORK`, `VECTOR_STORE`, `EMBED_MODEL`, embedding dimension, and collection name. The search service also needs `GROQ_API_KEY`. The ingestion service needs `PDF_PARSER`, `PDF_DIR`, and Git-sync configuration.

The default embedding model is `BAAI/bge-small-en-v1.5` (384 dimensions). The vector database is shared by both services.

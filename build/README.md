# RAG application services

The application runs as two roles from the same source tree. Set `SERVICE_ROLE=store` for document ingestion or `SERVICE_ROLE=search` for question answering.

## rag-store

- Runs git-sync sidecar and watches the runbook directory.
- Parses PDFs using Docling, PyMuPDF4LLM, or PyMuPDF.
- Splits pages into chunks and generates document embeddings.
- Writes chunks and source metadata to Qdrant or ChromaDB.
- Exposes `POST /index`, `GET /documents`, `GET /health`, and the internal `GET /internal/corpus` endpoint.

## rag-search

- Does not mount or parse the PDF repository.
- Loads the indexed chunk corpus from rag-store.
- Builds the BM25 keyword index in its own process.
- Performs query embedding, semantic search, BM25 retrieval, and reciprocal-rank fusion.
- Calls Groq to generate grounded answers.
- Exposes `POST /ask`, `GET /documents`, and `GET /health`.

rag-search refreshes its BM25 corpus from rag-store periodically. Keep the internal store Service private to the Kubernetes cluster.

## Build

Store image (full dependencies, including PDF parsers):

```bash
docker build -f build/Dockerfile -t rag-store:local ./build
```

Search image (excludes PDF parser dependencies):

```bash
docker build -f build/Dockerfile \
  --build-arg REQUIREMENTS_FILE=requirements-search.txt \
  -t rag-search:local ./build
```

## Configuration

Both services must use the same `RAG_FRAMEWORK`, `VECTOR_STORE`, `EMBED_MODEL`, and collection name. The search service also needs `GROQ_API_KEY`. The store service needs `PDF_PARSER`, `PDF_DIR`, and Git-sync configuration.

The default embedding model is `BAAI/bge-small-en-v1.5` (384 dimensions). The vector database is shared by both services.

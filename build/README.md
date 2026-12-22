# RAG application services

The application source is shared under `build/app/`. Ingestion and search have separate Dockerfiles, dependency manifests, images, and Helm charts.

```text
build/
├── app/                  # Shared application source
├── ingestion/
│   ├── Dockerfile
│   └── requirements.txt
└── search/
    ├── Dockerfile
    └── requirements.txt
```

## rag-ingestion

- Watches the runbook directory through the Git-sync sidecar.
- Parses PDFs using Docling, PyMuPDF4LLM, or PyMuPDF.
- Chunks documents, generates embeddings, and writes to ChromaDB or Qdrant.

## rag-search

- Loads indexed chunks and metadata from rag-ingestion.
- Builds and refreshes its local BM25 index.
- Performs query embedding, semantic search, BM25 retrieval, reciprocal-rank fusion, and Groq answer generation.
- Does not need PDF parser dependencies.

## Build images

Run both commands from the repository root. The repository root (`.`) is the Docker build context; paths in the Dockerfiles are relative to it.

```bash
docker build -f build/ingestion/Dockerfile -t rag-ingestion:local .
docker build -f build/search/Dockerfile -t rag-search:local .
```

Both images use multi-stage builds and run as non-root UID 10001. The search image excludes PDF parsing libraries.

## Shared configuration

Both services must use the same `RAG_FRAMEWORK`, `VECTOR_STORE`, `EMBED_MODEL`, embedding dimension, and collection name. Search also needs `GROQ_API_KEY`; ingestion needs `PDF_PARSER`, `PDF_DIR`, and Git-sync configuration.

The default embedding model is `BAAI/bge-small-en-v1.5` (384 dimensions).

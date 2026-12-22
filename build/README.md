# RAG application services

The application source is shared under `app/`, while the two services have separate build directories, Dockerfiles, dependency manifests, images, and Helm charts.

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

- Runs the Git-sync sidecar and watches the runbook directory.
- Parses PDFs using Docling, PyMuPDF4LLM, or PyMuPDF.
- Splits pages into chunks, generates document embeddings, and writes to ChromaDB or Qdrant.
- Dockerfile: `ingestion/Dockerfile`.
- Dependencies: `ingestion/requirements.txt`.

## rag-search

- Does not mount or parse the PDF repository.
- Loads indexed chunk text and metadata from rag-ingestion.
- Builds and refreshes the BM25 keyword index in its own process.
- Performs query embedding, semantic search, BM25 retrieval, reciprocal-rank fusion, and Groq answer generation.
- Dockerfile: `search/Dockerfile`.
- Dependencies: `search/requirements.txt`.

Keep the ingestion Service private to the Kubernetes cluster. Do not expose `/internal/corpus` publicly.

## Build images

Run these commands from the repository root. The build context remains `./build` because both images use the shared `app/` source directory.

```bash
docker build -f build/ingestion/Dockerfile \
  -t rag-ingestion:local ./build

docker build -f build/search/Dockerfile \
  -t rag-search:local ./build
```

The search image excludes PDF parser dependencies and unnecessary PDF-related runtime libraries. Both images use multi-stage builds and run as non-root UID 10001.

## Shared configuration

Both services must use the same `RAG_FRAMEWORK`, `VECTOR_STORE`, `EMBED_MODEL`, embedding dimension, and collection name. The search service also needs `GROQ_API_KEY`. The ingestion service needs `PDF_PARSER`, `PDF_DIR`, and Git-sync configuration.

The default embedding model is `BAAI/bge-small-en-v1.5` (384 dimensions). The vector database is shared by both services.

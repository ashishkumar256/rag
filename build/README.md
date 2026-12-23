# RAG application services

The application is split into independent ingestion and search applications. Only reusable configuration, backend selection, and API schemas live in `common/`.

```text
build/
├── common/
│   ├── backend_factory.py
│   ├── config.py
│   ├── schemas.py
│   └── backends/
├── ingestion/
│   ├── app/main.py
│   ├── Dockerfile
│   └── requirements.txt
└── search/
    ├── app/main.py
    ├── Dockerfile
    └── requirements.txt
```

## Build images

Run from the repository root:

```bash
docker build -f build/ingestion/Dockerfile -t rag-ingestion:local ./build
docker build -f build/search/Dockerfile -t rag-search:local ./build
```

Each Dockerfile copies only its own FastAPI application plus the shared `common/` package. Ingestion includes PDF parsing dependencies; search does not.

Both services must use matching `RAG_FRAMEWORK`, `VECTOR_STORE`, `EMBED_MODEL`, embedding dimension, and collection. Ingestion parses, chunks, embeds, and indexes runbooks. Search synchronizes chunk text from the ingestion internal corpus API and performs hybrid retrieval and Groq generation.

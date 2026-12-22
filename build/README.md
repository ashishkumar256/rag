# RAG application services

The application source is shared under `app/`. Each service has its own Dockerfile and dependency manifest. Use the parent `build/` directory as the Docker build context so the image can access both the shared source and the selected service files.

```text
build/
├── app/
├── ingestion/
│   ├── Dockerfile
│   └── requirements.txt
└── search/
    ├── Dockerfile
    └── requirements.txt
```

## Build from each service directory

From `build/search/`:

```bash
docker build -f Dockerfile -t rag-search:local ..
```

From `build/ingestion/`:

```bash
docker build -f Dockerfile -t rag-ingestion:local ..
```

The final `..` is intentional: it sets `build/` as the context, making sibling `app/` and service directories available to Docker. Do not use `.` as the context from inside a service directory.

Both images use multi-stage builds and run as non-root UID 10001. The search image excludes PDF parsing dependencies.

Both services must use matching `RAG_FRAMEWORK`, `VECTOR_STORE`, `EMBED_MODEL`, embedding dimension, and collection name. Search also needs `GROQ_API_KEY`; ingestion needs PDF parser and Git-sync configuration.

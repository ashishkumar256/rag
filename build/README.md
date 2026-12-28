# RAG application services

The platform is split into six workloads. Shared backend selection, vector-store helpers, and API schemas live in `common/`.

```text
build/
├── common/
│   ├── backend_factory.py
│   ├── config.py
│   ├── schemas.py
│   └── backends/
├── parser/
├── chunker/
├── embedder/
├── retrieval/
└── distiller/
```

## Build images

Run from the repository root:

```bash
docker build --build-arg PDF_PARSER=pymupdf -f build/parser/Dockerfile -t rag-parser:local ./build
docker build -f build/chunker/Dockerfile -t rag-chunker:local ./build
docker build -f build/embedder/Dockerfile -t rag-embedder:local ./build
docker build -f build/retrieval/Dockerfile -t rag-retrieval:local ./build
docker build -f build/distiller/Dockerfile -t rag-distiller:local ./build
```

The parser extracts page-level text. Chunker reads the parser API, produces stable chunk IDs and source metadata, and posts chunk batches to embedder. Embedder owns document embedding and vector indexing. Retrieval owns query embedding, dense/BM25 retrieval, and RRF. Distiller owns the cross-encoder and reranks candidates before Retrieval sends context to Groq.

Set `RAG_FRAMEWORK` to `langchain-core` or `haystack` and `VECTOR_STORE` to `chroma` or `qdrant`. Keep embedding model, dimension, and collection consistent between embedder and retrieval.

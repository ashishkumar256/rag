# Runbook RAG

A Kubernetes-deployable Retrieval-Augmented Generation platform for querying PDF runbooks. The application is split into two independently deployable services so the PDF parsing stack does not need to be installed in the search API image.

## Architecture

- **rag-store** — git-sync, PDF parsing, chunking, document embeddings, and vector-store writes.
- **rag-search** — query embeddings, semantic retrieval, BM25 keyword retrieval, reciprocal-rank fusion, and Groq answer generation.
- **Qdrant or ChromaDB** — shared persistent vector database.
- **Internal corpus endpoint** — rag-store exposes indexed chunk text and metadata to rag-search. rag-search builds its in-memory BM25 index from this corpus and refreshes it periodically.

The store service is the only service that needs the PDF parser dependencies. The search image uses `requirements-search.txt`, which excludes Docling, PyMuPDF4LLM, PyMuPDF, and PyPDF.

## Build images

Build and push the store image with the full parser dependencies:

```bash
docker build -f build/Dockerfile \
  -t ashishkumar256/rag-store:6 ./build
docker push ashishkumar256/rag-store:6
```

Build and push the lighter search image without PDF parser dependencies:

```bash
docker build -f build/Dockerfile \
  --build-arg REQUIREMENTS_FILE=requirements-search.txt \
  -t ashishkumar256/rag-search:6 ./build
docker push ashishkumar256/rag-search:6
```

## Deploy with Helm

Example using Haystack, Qdrant, and Docling:

```bash
helm upgrade --install rag ./charts \
  --namespace ai \
  --create-namespace \
  --set credentials.groqApiKey="gsk_xyz" \
  --set storeImage.repository=ashishkumar256/rag-store \
  --set storeImage.tag=6 \
  --set searchImage.repository=ashishkumar256/rag-search \
  --set searchImage.tag=6 \
  --set rag.framework=haystack \
  --set rag.vectorStore=qdrant \
  --set rag.pdfParser=docling
```

The public API Service routes to rag-search. rag-store is exposed only through an internal ClusterIP Service for corpus synchronization. Git-sync runs alongside rag-store, not rag-search.

## API

- `GET /health` — service role, selected framework, vector store, and readiness.
- `GET /documents` — indexed source documents.
- `POST /ask` — query and answer endpoint on rag-search.
- `POST /index` — manual re-index endpoint on rag-store.
- `GET /internal/corpus` — internal chunk corpus endpoint used by rag-search.

Example query:

```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I troubleshoot an EKS Gateway API deployment?","top_k":5}'
```

## Configuration

`rag.framework` supports `langchain-core` and `haystack`. `rag.vectorStore` supports `chroma` and `qdrant`. `rag.pdfParser` supports `docling`, `pymupdf4llm`, and `pymupdf`.

The default embedding model is `BAAI/bge-small-en-v1.5` with dimension 384. The store and search services must use the same embedding model and dimension.

## Hybrid retrieval

rag-store writes chunk text and metadata to the selected vector store. rag-search retrieves semantic matches from the vector store and keyword matches using BM25, then combines both rankings with reciprocal-rank fusion. The BM25 corpus is synchronized from rag-store, so it is not tied to a single rag-search process or an in-memory index created during ingestion. Each rag-search replica maintains its own refreshed BM25 copy.

The internal corpus endpoint is intended for in-cluster service communication and should not be exposed through Ingress or a public LoadBalancer.

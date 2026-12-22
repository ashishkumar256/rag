# Runbook RAG

A Kubernetes-deployable Retrieval-Augmented Generation platform for querying PDF runbooks. The application is split into two independently deployable services with separate Helm charts and Docker images.

## Architecture

- **rag-ingestion** — git-sync, PDF parsing, chunking, document embeddings, and vector-store writes.
- **rag-search** — query embeddings, semantic retrieval, BM25 keyword retrieval, reciprocal-rank fusion, and Groq answer generation.
- **ChromaDB or Qdrant** — shared persistent vector database. The ingestion chart provisions the selected database; the search chart connects to it.
- **Internal corpus API** — rag-ingestion exposes indexed chunk text and metadata to rag-search. rag-search builds and refreshes its own BM25 index from this corpus.

Application code is separated under `build/ingestion/app` and `build/search/app`. The small `build/common` package contains shared backend adapters, configuration, and request/response schemas; neither service uses a role-switched application entry point. Only rag-ingestion needs PDF parser dependencies. Both services must use the same framework, vector store, embedding model, embedding dimension, and collection.

## Build and push images

Build and push the ingestion image:

```bash
docker build -f build/ingestion/Dockerfile \
  -t ashishkumar256/rag-ingestion:7 ./build
docker push ashishkumar256/rag-ingestion:7
```

Build and push the lighter search image:

```bash
docker build -f build/search/Dockerfile \
  -t ashishkumar256/rag-search:7 ./build
docker push ashishkumar256/rag-search:7
```

The Dockerfiles use separate dependency manifests: `build/ingestion/requirements.txt` and `build/search/requirements.txt`. Search omits the PDF parsing stack and uses a smaller runtime OS package set.

## Deploy independently with Helm

Install ingestion first. This chart creates the internal ingestion Service and the selected vector database.

```bash
helm upgrade --install rag-ingestion ./charts/rag-ingestion \
  --namespace ai \
  --create-namespace \
  --set image.repository=ashishkumar256/rag-ingestion \
  --set image.tag=7 \
  --set rag.framework=haystack \
  --set rag.vectorStore=qdrant \
  --set rag.pdfParser=docling
```

Install the search API separately. Its values must match the ingestion chart's framework, vector store, embedding model, dimension, and collection.

```bash
helm upgrade --install rag-search ./charts/rag-search \
  --namespace ai \
  --set image.repository=ashishkumar256/rag-search \
  --set image.tag=7 \
  --set rag.framework=haystack \
  --set rag.vectorStore=qdrant \
  --set credentials.groqApiKey='gsk_xyz'
```

The default service names are:

- Ingestion: `rag-ingestion.ai.svc.cluster.local:8000`
- Qdrant: `rag-ingestion-qdrant.ai.svc.cluster.local:6333`
- ChromaDB: `rag-ingestion-chroma.ai.svc.cluster.local:8000`
- Search: `rag-search.ai.svc.cluster.local:8000`

For ChromaDB, use `--set rag.vectorStore=chroma` on both installs. For Qdrant, use `--set rag.vectorStore=qdrant` on both installs.

The search chart does not create or manage the vector database. The ingestion chart currently owns its StatefulSet and PVC templates; retain the PVCs when upgrading or uninstalling it. For production, consider managing the vector database with its own lifecycle or using an externally managed instance.

## API

- `GET /health` — service role, framework, vector store, and indexed chunk count.
- `GET /documents` — indexed source documents.
- `POST /ask` — query and answer endpoint on rag-search.
- `POST /index` — manual re-index endpoint on rag-ingestion.
- `GET /internal/corpus` — internal corpus endpoint consumed by rag-search. Do not expose it through Ingress or a public LoadBalancer.

Example query:

```bash
kubectl -n ai port-forward svc/rag-search 8000:8000

curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I troubleshoot an EKS Gateway API deployment?","top_k":5}'
```

## Configuration

`rag.framework` supports `langchain-core` and `haystack`. `rag.vectorStore` supports `chroma` and `qdrant`. The ingestion chart's `rag.pdfParser` supports `docling`, `pymupdf4llm`, and `pymupdf`.

The default embedding model is `BAAI/bge-small-en-v1.5` with dimension 384. Keep the following settings identical in both charts:

- `rag.framework`
- `rag.vectorStore`
- `rag.embeddingModel`
- `rag.embeddingDim`
- `rag.collection`

## Hybrid retrieval

rag-ingestion writes chunk text and metadata to the selected vector store. rag-search retrieves semantic matches from the vector store and keyword matches using BM25, then combines both rankings with reciprocal-rank fusion. The BM25 corpus is synchronized from rag-ingestion, so each rag-search replica can maintain its own refreshed lexical index.

## Deploy both services with the umbrella chart

The `rag-platform` chart installs `rag-ingestion` and `rag-search` as local chart dependencies. From the repository root, first package the dependencies:

```bash
helm dependency update ./charts/rag-platform
```

Then install the complete platform:

```bash
helm upgrade --install rag-platform ./charts/rag-platform \
  --namespace ai \
  --create-namespace \
  --set rag-ingestion.rag.framework=haystack \
  --set rag-ingestion.rag.vectorStore=qdrant \
  --set rag-ingestion.rag.pdfParser=docling \
  --set rag-search.rag.framework=haystack \
  --set rag-search.rag.vectorStore=qdrant \
  --set rag-search.credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

Use matching framework, vector store, embedding model, dimension, and collection in both subcharts. See [the umbrella chart README](charts/rag-platform/README.md) for image overrides and options to disable either dependency. The two service charts can also be installed independently.

# rag-platform umbrella chart

The umbrella chart deploys six independent workloads: parser, chunker, embedder, vector database, search API, and distiller. The old monolithic `rag-ingestion` workload has been removed.

## Shared selectors

Set the framework and vector store once:

```yaml
global:
  vectorStore: qdrant # qdrant | chroma
  ragFramework: langchain-core # langchain-core | haystack
```

## Pipeline

- `rag-parser`: git-sync sidecar named `sync` plus the selected parser container.
- `rag-chunker`: selected framework container (`langchain` or `haystack`).
- `rag-embedder`: `fastembed` container, responsible for embedding and indexing.
- `rag-vectordb`: Qdrant or Chroma.
- `rag-search`: `api` container; retrieval, RRF, API orchestration and LLM calls.
- `rag-distiller`: `reranker` container; owns the cross-encoder model.

Index flow: parser → chunker → embedder → vector database.

Query flow: search → hybrid retrieval → RRF → distiller → LLM. Search readiness is gated on distiller readiness, so a missing reranker does not result in an RRF-only response.

## Install

```bash
helm dependency update ./charts/rag-platform
helm upgrade --install rag ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set global.vectorStore=qdrant \
  --set global.ragFramework=langchain-core \
  --set rag-search.credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

## NodePorts

| Service | Port |
|---|---:|
| Parser | 30800 |
| Search | 30802 |
| Qdrant HTTP | 30633 |
| Qdrant gRPC | 30634 |

Chunker, embedder, and distiller are ClusterIP-only internal services by default. No CPU/memory resource requests or limits are configured by the application charts.

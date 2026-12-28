# rag-platform umbrella chart

The umbrella chart deploys six independent workloads: parser, chunker, embedder, vector database, retrieval API, and distiller. The old monolithic `rag-ingestion` workload has been removed.

## Shared selectors

Set the framework, vector store, and embedding provider once:

```yaml
global:
  vectorStore: qdrant # qdrant | chroma
  ragFramework: langchain-core # langchain-core | haystack
  embeddingProvider: fastembed
```

The `embeddingProvider` selector controls the Embedder container name. The embedding model remains a separate setting and must be compatible with the selected provider.

## Pipeline

- `rag-parser`: git-sync sidecar named `sync` plus the selected parser container.
- `rag-chunker`: selected framework container (`langchain-core` or `haystack`).
- `rag-embedder`: container named from `global.embeddingProvider` (default: `fastembed`), responsible for embedding and indexing.
- `rag-vectordb`: Qdrant or Chroma.
- `rag-distiller`: `reranker` container; owns the cross-encoder model.
- `retrieval` Deployment: `api` container; exposed by the Kubernetes Service `retrieval`; handles query embedding, retrieval, RRF, API orchestration and LLM calls.

Index flow: parser → chunker → embedder → vector database.

Query flow: retrieval → hybrid retrieval → RRF → distiller → LLM. Retrieval readiness is gated on distiller readiness, so a missing reranker does not result in an RRF-only response.

## Install

```bash
helm dependency update ./charts/rag-platform
helm upgrade --install rag ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set global.vectorStore=qdrant \
  --set global.ragFramework=langchain-core \
  --set global.embeddingProvider=fastembed \
  --set rag-retrieval.credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

## NodePorts

| Service | NodePort |
|---|---:|
| Parser | 30801 |
| Chunker | 30802 |
| Retrieval API | 30800 |
| Embedder | 30803 |
| Distiller | 30804 |
| Chroma HTTP (when selected) | 30632 |
| Qdrant HTTP (when selected) | 30633 |
| Qdrant gRPC (when selected) | 30634 |

All six workloads expose their HTTP services through NodePort. Only the selected vector database is deployed. Internal service DNS names and ports remain available for in-cluster communication. No CPU/memory resource requests or limits are configured by the application charts.

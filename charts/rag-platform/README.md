# rag-platform umbrella chart

The umbrella chart deploys six independent workloads: parser, chunker, embedder, vector database, retrieval API, and distiller. The old monolithic `rag-ingestion` workload has been removed.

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
- `rag-distiller`: `reranker` container; owns the cross-encoder model.
- `rag-search` Deployment: `api` container; exposed internally by the Kubernetes Service `retrieval`; handles query embedding, retrieval, RRF, API orchestration and LLM calls.

Index flow: parser → chunker → embedder → vector database.

Query flow: retrieval → hybrid retrieval → RRF → distiller → LLM. Retrieval readiness is gated on distiller readiness, so a missing reranker does not result in an RRF-only response.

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

| Service | NodePort |
|---|---:|
| Parser | 30800 |
| Chunker | 30801 |
| Retrieval API | 30802 |
| Embedder | 30803 |
| Distiller | 30804 |
| Chroma HTTP (when selected) | 30632 |
| Qdrant HTTP (when selected) | 30633 |
| Qdrant gRPC (when selected) | 30634 |

All six workloads expose their HTTP services through NodePort. Only the selected vector database is deployed. Internal service DNS names and ports remain available for in-cluster communication. No CPU/memory resource requests or limits are configured by the application charts.

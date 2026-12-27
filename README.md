# Runbook RAG

A Kubernetes-deployable Retrieval-Augmented Generation platform for querying PDF runbooks.

## Workload architecture

| Deployment | Container | Responsibility |
|---|---|---|
| `rag-parser` | `sync` + selected parser (`pymupdf`, `pymupdf4llm`, or `docling`) | Synchronize PDFs and extract page text |
| `rag-chunker` | `langchain` or `haystack` | Split parsed pages into stable chunks and preserve source metadata |
| `rag-embedder` | `fastembed` | Generate document embeddings and index chunks |
| `rag-vectordb` | `qdrant` or `chroma` | Persist vectors and retrieval payloads |
| `rag-search` | `api` | Query embedding, hybrid retrieval, RRF, orchestration and Groq answer generation |
| `rag-distiller` | `reranker` | Cross-encoder reranking of the RRF candidate set |

Indexing flow: **parser → chunker → embedder → vectordb**.

Query flow: **search → dense/BM25 retrieval → RRF → distiller → LLM**. The reranker model is loaded only by `rag-distiller`. Search readiness requires the distiller to report ready; search never silently falls back to unreranked results.

The parser owns its parsed-data PVC. The chunker reads parsed pages through the parser API and sends chunk batches to the embedder API. Search obtains the chunk corpus from the chunker for Chroma BM25; Qdrant uses its native dense+sparse hybrid retrieval.

## Build and push images

Run from the repository root:

```bash
docker build --build-arg PDF_PARSER=pymupdf -f build/parser/Dockerfile -t ashishkumar256/rag-parser:4 ./build
docker build -f build/chunker/Dockerfile -t ashishkumar256/rag-chunker:1 ./build
docker build -f build/embedder/Dockerfile -t ashishkumar256/rag-embedder:1 ./build
docker build -f build/search/Dockerfile -t ashishkumar256/rag-search:10 ./build
docker build -f build/distiller/Dockerfile -t ashishkumar256/rag-distiller:1 ./build

docker push ashishkumar256/rag-parser:4
docker push ashishkumar256/rag-chunker:1
docker push ashishkumar256/rag-embedder:1
docker push ashishkumar256/rag-search:10
docker push ashishkumar256/rag-distiller:1
```

Use `PDF_PARSER=pymupdf4llm` or `PDF_PARSER=docling` at parser build time to select another parser.

## Deploy

```bash
helm dependency update ./charts/rag-platform

helm upgrade --install rag ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set global.vectorStore=qdrant \
  --set global.ragFramework=langchain-core \
  --set rag-search.credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

Use `global.vectorStore=chroma` for Chroma or `global.ragFramework=haystack` for Haystack. Shared framework and vector-store choices are set once under `global`. Groq credentials are injected through a Kubernetes Secret as `GROQ_API_KEY`.

## Services

| Service | Internal endpoint | Local NodePort |
|---|---|---:|
| Parser | `http://rag-parser:8000` | 30800 |
| Search API | `http://rag-search:8000` | 30802 |
| Chunker | `http://rag-chunker:8000` | ClusterIP |
| Embedder | `http://rag-embedder:8000` | ClusterIP |
| Distiller | `http://rag-distiller:8000` | ClusterIP |
| Qdrant HTTP | `http://rag-vectordb-qdrant:6333` | 30633 |
| Qdrant gRPC | `rag-vectordb-qdrant:6334` | 30634 |

## Operational notes

- The chunker preserves `file`, `page`, `chunk_index`, `corpus_index`, and stable `chunk_id` metadata.
- The embedder indexes with stable chunk IDs so reprocessing does not require deleting the vector collection.
- Qdrant BM25/sparse index initialization is performed after embedding batches are written.
- The distiller exposes `/health/live`, `/health/ready`, `/health/status`, and `/rerank`. Readiness stays 503 until the model is loaded and smoke-tested.
- Search exposes `/health/live`, `/health/ready`, `/health/status`, `/ask`, and `/documents`.
- No CPU or memory requests/limits are set by these workload charts.

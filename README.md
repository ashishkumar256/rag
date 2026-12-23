# Runbook RAG

A Kubernetes-deployable Retrieval-Augmented Generation platform for querying PDF runbooks. The application is split into three independently deployable services, each with its own Docker image and Helm chart.

## Architecture

- **rag-parser** — git-sync, PDF parsing, header/footer handling, and page-level text plus metadata. Supports PyMuPDF4LLM, Docling, and PyMuPDF.
- **rag-ingestion** — consumes parsed pages from rag-parser, chunks documents, creates embeddings, and writes to ChromaDB or Qdrant.
- **rag-search** — query embeddings, semantic retrieval, BM25 keyword retrieval, reciprocal-rank fusion, and Groq answer generation.
- **ChromaDB or Qdrant** — shared persistent vector database. The ingestion chart provisions the selected database; search connects to it.

The service flow is:

```text
Git repository
    |
    v
rag-parser  -- page corpus API -->  rag-ingestion
                                      |
                                      +-- chunks / embeddings --> ChromaDB or Qdrant
                                                                      |
rag-search  <---------------- indexed chunk corpus ------------------+
    |
    +-- hybrid retrieval + Groq answer
```

Application code is separated under `build/parser/app`, `build/ingestion/app`, and `build/search/app`. The small `build/common` package contains shared backend adapters, configuration, and request/response schemas. Only the parser image includes the PDF extraction stack; ingestion retains chunking and vector-store dependencies.

## Build and push images

Build and push the parser image:

```bash
docker build -f build/parser/Dockerfile -t ashishkumar256/rag-parser:1 ./build
docker push ashishkumar256/rag-parser:1
```

Build and push ingestion:

```bash
docker build -f build/ingestion/Dockerfile -t ashishkumar256/rag-ingestion:7 ./build
docker push ashishkumar256/rag-ingestion:7
```

Build and push search:

```bash
docker build -f build/search/Dockerfile -t ashishkumar256/rag-search:6 ./build
docker push ashishkumar256/rag-search:6
```

## Deploy independently with Helm

Install the parser first. It owns Git sync and exposes the parsed page corpus only through a ClusterIP service.

```bash
helm upgrade --install rag-parser ./charts/rag-parser \
  --namespace ai --create-namespace \
  --set image.repository=ashishkumar256/rag-parser \
  --set image.tag=1 \
  --set rag.pdfParser=pymupdf4llm
```

Install ingestion. It fetches parsed pages from the parser service and owns the selected vector database.

```bash
helm upgrade --install rag-ingestion ./charts/rag-ingestion \
  --namespace ai \
  --set image.repository=ashishkumar256/rag-ingestion \
  --set image.tag=7 \
  --set rag.framework=haystack \
  --set rag.vectorStore=qdrant
```

Install search separately:

```bash
helm upgrade --install rag-search ./charts/rag-search \
  --namespace ai \
  --set image.repository=ashishkumar256/rag-search \
  --set image.tag=7 \
  --set rag.framework=haystack \
  --set rag.vectorStore=qdrant \
  --set credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

The default service names are `rag-parser.ai.svc.cluster.local:8000`, `rag-ingestion.ai.svc.cluster.local:8000`, `rag-ingestion-qdrant.ai.svc.cluster.local:6333`, `rag-ingestion-chroma.ai.svc.cluster.local:8000`, and `rag-search.ai.svc.cluster.local:8000`.

For independent installs, configure `charts/rag-ingestion/values.yaml` parser service name and port to match the parser release. Keep framework, vector store, embedding model, embedding dimension, and collection settings identical between ingestion and search.

## Deploy all services with the umbrella chart

From the repository root:

```bash
helm dependency update ./charts/rag-platform
helm upgrade --install rag-platform ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set rag-ingestion.rag.framework=haystack \
  --set rag-ingestion.rag.vectorStore=qdrant \
  --set rag-search.rag.framework=haystack \
  --set rag-search.rag.vectorStore=qdrant \
  --set rag-search.credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

See [the umbrella chart README](charts/rag-platform/README.md) for image overrides and configuration.

## API

| Service | Endpoint | Purpose |
|---|---|---|
| rag-parser | `GET /health` | Parser health and parsed page count |
| rag-parser | `POST /parse-all` | Force a full PDF parse |
| rag-parser | `GET /documents` | Source PDF files and parse errors |
| rag-parser | `GET /internal/corpus` | Internal page-level text and metadata |
| rag-ingestion | `GET /health` | Ingestion health and indexed chunk count |
| rag-ingestion | `POST /index` | Fetch parser corpus and rebuild vector index |
| rag-ingestion | `GET /internal/corpus` | Internal indexed chunks consumed by search |
| rag-search | `POST /ask` | Query and answer endpoint |
| rag-search | `GET /documents` | Indexed source documents |

Do not expose either `/internal/corpus` endpoint through Ingress or a public LoadBalancer.

## Configuration

- Parser: `rag-parser.rag.pdfParser` supports `docling`, `pymupdf4llm`, and `pymupdf`.
- Parser header/footer margins: `rag-parser.rag.pdfHeaderMargin` and `rag-parser.rag.pdfFooterMargin`.
- Ingestion/search framework: `rag.framework` supports `langchain-core` and `haystack`.
- Vector store: `rag.vectorStore` supports `chroma` and `qdrant`.
- Default embedding model: `BAAI/bge-small-en-v1.5`, dimension 384.

## Hybrid retrieval

rag-ingestion writes chunk text and metadata to the selected vector store. rag-search retrieves semantic matches and keyword matches using BM25, then combines both rankings with reciprocal-rank fusion. The BM25 corpus is synchronized from rag-ingestion, so each search replica can maintain its own refreshed lexical index.

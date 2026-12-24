# Runbook RAG

A Kubernetes-deployable Retrieval-Augmented Generation platform for querying PDF runbooks.

## Architecture

- **rag-parser** — one-replica StatefulSet; git-syncs PDF runbooks, parses them with lightweight PyMuPDF, and persists page-level JSONL plus a manifest on its own PVC.
- **rag-ingestion** — fetches parsed pages from the parser REST API in batches, chunks and embeds them, and indexes ChromaDB or Qdrant.
- **rag-search** — hybrid semantic/BM25 retrieval, RRF, reranking, and Groq answer generation.
- **ChromaDB or Qdrant** — persistent vector database.

The parser PVC is not mounted by ingestion. Parser-to-ingestion communication is HTTP through the Kubernetes Service. The parser writes one page at a time and atomically publishes each parsed PDF, keeping parser memory usage low.

## Build and push images

    docker build --build-arg PDF_PARSER=pymupdf \
      -f build/parser/Dockerfile -t ashishkumar256/rag-parser:3 ./build
    docker push ashishkumar256/rag-parser:3

    docker build -f build/ingestion/Dockerfile \
      -t ashishkumar256/rag-ingestion:9 ./build
    docker push ashishkumar256/rag-ingestion:9

    docker build -f build/search/Dockerfile \
      -t ashishkumar256/rag-search:6 ./build
    docker push ashishkumar256/rag-search:6

## Deploy with the umbrella Helm chart

From the repository root:

    helm dependency update ./charts/rag-platform

    helm upgrade --install rag ./charts/rag-platform \
      --namespace ai --create-namespace \
      --set rag-parser.enabled=true \
      --set rag-ingestion.enabled=true \
      --set rag-search.enabled=true \
      --set global.vectorStore=qdrant \
      --set global.ragFramework=langchain-core \
      --set rag-parser.image.tag=3 \
      --set rag-ingestion.image.tag=9 \
      --set rag-search.credentials.groqApiKey='YOUR_GROQ_API_KEY'

Use **global.ragFramework=haystack** to select Haystack. The parser image uses PyMuPDF by default and does not load Docling or PyMuPDF4LLM.

## Parser API

| Endpoint | Purpose |
|---|---|
| GET /health | Parser status and parsed page count |
| GET /documents | Parsed PDFs, checksums, and page counts |
| GET /documents/{id}/manifest | Manifest for one PDF |
| GET /documents/{id}/pages?offset=0&limit=100 | Paginated page content and metadata |
| POST /parse-all | Force re-parse of the source PDFs |

Inside namespace **ai**, ingestion uses **http://rag-parser:8000**. For local access, the parser NodePort is **30800**.

## Storage and recovery

The parser StatefulSet creates its own PVC through volumeClaimTemplates. The PVC survives Pod replacement. With a node-local StorageClass such as local-path, the volume remains tied to its node; use network-backed storage for node-independent recovery.

Ingestion fetches pages in batches (default 100, configurable with **--set rag-ingestion.batchSize=100**). Stable chunk IDs allow retries without recreating the vector collection. Qdrant remains the durable vector store.

## Retrieval

Ingestion stores chunk text and metadata in the vector store. Search combines semantic retrieval with BM25 keyword retrieval using reciprocal-rank fusion, then applies the configured cross-encoder reranker before generating an answer with Groq.

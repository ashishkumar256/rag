# rag-platform umbrella chart

This chart installs the rag-parser, rag-ingestion, and rag-search application charts. ChromaDB or Qdrant is deployed by the parent chart.

## Prepare dependencies

Run from the repository root:

    helm dependency update ./charts/rag-platform

## Enable application charts

The parser is disabled by default; ingestion and search are enabled by default.

    --set rag-parser.enabled=true \
    --set rag-ingestion.enabled=true \
    --set rag-search.enabled=true

## Select vector database and RAG framework

The parent chart owns the shared selectors:

    --set global.vectorStore=qdrant
    --set global.ragFramework=langchain-core

Use **haystack** instead of **langchain-core** to select Haystack.

ChromaDB is exposed internally as **rag-vectordb-chroma:8000**; Qdrant is exposed as **rag-vectordb-qdrant:6333** (HTTP) and **:6334** (gRPC).

## Parser architecture and storage

The parser runs as a one-replica StatefulSet. Its volumeClaimTemplates creates a dedicated PVC named **parsed-data-rag-parser-0** with the default StatefulSet name. Parsed JSONL pages and the manifest live on that PVC.

The parser uses **PyMuPDF** by default. It hashes source PDFs in streaming blocks, extracts one page at a time, and writes each document to a temporary JSONL file before atomically replacing the previous parsed file. This keeps parser memory use low; parsing can take longer.

Ingestion does not mount the parser PVC. It calls the parser Service and reads pages in batches.

Parser API:

| Method and endpoint | Purpose |
|---|---|
| GET /health | Parser status and page count |
| GET /documents | List parsed PDFs, checksums, and page counts |
| GET /documents/{id}/manifest | Metadata for one parsed PDF |
| GET /documents/{id}/pages?offset=0&limit=100 | Paginated page text and metadata |
| POST /parse-all | Force a full PDF re-parse |

Inside namespace **ai**, the parser Service is available at **http://rag-parser:8000**. The default NodePort is **30800**.

The StatefulSet PVC survives parser Pod replacement. With local-path, the PV is still node-local: if the node is permanently lost, Kubernetes cannot move the underlying data to another node. Use a network-backed StorageClass for node-independent recovery.

## Build images

Build the lightweight parser image:

    docker build --build-arg PDF_PARSER=pymupdf \
      -f build/parser/Dockerfile -t ashishkumar256/rag-parser:3 ./build
    docker push ashishkumar256/rag-parser:3

Build ingestion:

    docker build -f build/ingestion/Dockerfile \
      -t ashishkumar256/rag-ingestion:9 ./build
    docker push ashishkumar256/rag-ingestion:9

Search image remains **ashishkumar256/rag-search:6**.

## Install the platform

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

Set **global.ragFramework=haystack** if you want Haystack instead. Keep the framework, vector store, embedding model, embedding dimension, and collection settings consistent between ingestion and search.

## Ingestion behavior

Ingestion fetches a manifest from the parser and requests pages in batches. **rag-ingestion.batchSize** controls the number of pages fetched per request (default 100). Stable chunk IDs make retries idempotent; normal ingestion does not recreate the vector collection, so restarting ingestion does not wipe Qdrant.

The search service continues to consume the indexed chunk corpus from the ingestion API for BM25.

## NodePort access (local cluster)

| Service | NodePort | Local URL |
|---|---:|---|
| rag-parser | 30800 | http://localhost:30800 |
| rag-ingestion | 30801 | http://localhost:30801 |
| rag-search | 30802 | http://localhost:30802 |

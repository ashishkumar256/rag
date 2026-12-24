# rag-platform umbrella chart

This chart installs the independent `rag-parser`, `rag-ingestion`, and `rag-search` application charts. ChromaDB or Qdrant is deployed directly by the parent chart from `templates/`.

## Prepare dependencies

Run from the repository root:

```bash
helm dependency update ./charts/rag-platform
```

## Enable application charts at runtime

The parser is disabled by default; ingestion and search are enabled by default. Enable or disable each application chart with `--set`:

```bash
--set rag-parser.enabled=true \
--set rag-ingestion.enabled=true \
--set rag-search.enabled=true
```

## Select the vector database and RAG framework

The parent chart owns the shared selectors:

```bash
--set global.vectorStore=chroma
# or qdrant
--set global.vectorStore=qdrant

--set global.ragFramework=langchain-core
# or haystack
--set global.ragFramework=haystack
```

The ingestion and search services use these shared values. Do not set separate framework or vector-store values on the child charts.

ChromaDB is exposed internally as `rag-vectordb-chroma:8000`; Qdrant is exposed as `rag-vectordb-qdrant:6333` (HTTP) and `:6334` (gRPC). Persistence, image, and storage-class settings are configured at the parent level under `chroma` and `qdrant`.

## Configure the reranker

The search service uses a cross-encoder after hybrid retrieval and RRF. RRF supplies a candidate pool (at least 15 chunks); the reranker scores those candidates against the question and the search service passes the highest-ranked `topK` chunks to the LLM.

The umbrella chart enables reranking by default with `BAAI/bge-reranker-base`. The model is downloaded by FastEmbed when the search service starts; it is not baked into the Docker image. This model download is approximately 1 GB.

Override or disable it with:

```bash
--set rag-search.reranker.enabled=true \
--set rag-search.reranker.model=BAAI/bge-reranker-base

# Disable reranking and retain the previous RRF-only ordering:
--set rag-search.reranker.enabled=false
```

The `/ask` response includes `reranker_score` for each returned source when reranking is enabled. Reranker scores are relevance scores, not probabilities.

## Build a parser image with one PDF engine

The parser Dockerfile installs only the selected PDF engine. Supported build arguments are `docling`, `pymupdf4llm`, and `pymupdf`. The default is `pymupdf4llm`.

Build from the repository root:

```bash
docker build --build-arg PDF_PARSER=docling \
  -f build/parser/Dockerfile -t ashishkumar256/rag-parser:docling ./build

docker build --build-arg PDF_PARSER=pymupdf4llm \
  -f build/parser/Dockerfile -t ashishkumar256/rag-parser:pymupdf4llm ./build

docker build --build-arg PDF_PARSER=pymupdf \
  -f build/parser/Dockerfile -t ashishkumar256/rag-parser:pymupdf ./build
```

The selected build argument is baked into the image as `BUILT_PDF_PARSER`. At deployment, set `rag-parser.rag.pdfParser` to the same value. The application validates the runtime setting against the image at startup and exits with a clear error if they differ.

For example, use the matching Docling image and runtime setting:

```bash
--set rag-parser.image.repository=ashishkumar256/rag-parser \
--set rag-parser.image.tag=docling \
--set rag-parser.rag.pdfParser=docling
```

Or use the smaller PyMuPDF image:

```bash
--set rag-parser.image.repository=ashishkumar256/rag-parser \
--set rag-parser.image.tag=pymupdf \
--set rag-parser.rag.pdfParser=pymupdf
```

The parser is framework-neutral; `global.ragFramework` controls ingestion and search only. Parser dependencies are split into `requirements-docling.txt`, `requirements-pymupdf4llm.txt`, and `requirements-pymupdf.txt`, with shared API dependencies in `requirements.txt`.

## Install the platform

```bash
helm upgrade --install rag ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set rag-parser.enabled=true \
  --set rag-ingestion.enabled=true \
  --set rag-search.enabled=true \
  --set global.vectorStore=qdrant \
  --set global.ragFramework=haystack \
  --set rag-parser.image.tag=docling \
  --set rag-parser.rag.pdfParser=docling
```

The parser chart owns Git synchronization and PDF parsing. The ingestion chart fetches parsed page text from the parser, chunks it, creates embeddings, and writes to the selected vector database. The search chart consumes the indexed chunk corpus and serves question-answer requests.

Keep the framework, vector store, embedding model, embedding dimension, and collection settings consistent between ingestion and search.

## Configure images

```bash
--set rag-parser.image.repository=ashishkumar256/rag-parser \
--set rag-parser.image.tag=docling \
--set rag-ingestion.image.repository=ashishkumar256/rag-ingestion \
--set rag-ingestion.image.tag=7 \
--set rag-search.image.repository=ashishkumar256/rag-search \
--set rag-search.image.tag=6
```

## Git repository and parser configuration

The parser chart defaults to the runbooks in `ashishkumar256/rag`, branch `dev`. Override `rag-parser.runbooks.repository`, `rag-parser.runbooks.ref`, or `rag-parser.runbooks.existingSecret` for another repository or private Git credentials.

Header and footer clipping margins are configured with `rag-parser.rag.pdfHeaderMargin` and `rag-parser.rag.pdfFooterMargin`.

## Install application charts independently

```bash
helm upgrade --install rag-parser ./charts/rag-platform/charts/rag-parser -n ai --create-namespace
helm upgrade --install rag-ingestion ./charts/rag-platform/charts/rag-ingestion -n ai
helm upgrade --install rag-search ./charts/rag-platform/charts/rag-search -n ai
```

When installing application charts independently, configure the external parser, ingestion API, and vector database endpoints accordingly. The parent chart's vector database templates are not included in standalone subchart installs.

## NodePort access (single-node/local cluster)

The umbrella chart exposes the three application Services as NodePorts by default. Fixed host ports are:

| Service | NodePort | Local URL |
|---|---:|---|
| rag-parser | 30800 | http://localhost:30800 |
| rag-ingestion | 30801 | http://localhost:30801 |
| rag-search | 30802 | http://localhost:30802 |

The internal ClusterIP DNS names and service ports remain unchanged, so parser-to-ingestion and ingestion-to-search traffic continues to use the in-cluster Services. The NodePorts are additional access paths. Ensure these ports are free and permitted by the node firewall. If the Kubernetes node runs inside a VM/container, localhost access depends on that environment publishing the node ports to the host.

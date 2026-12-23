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

## Select the vector database

The parent chart owns the vector database resources and configuration. Select exactly one backend using the parent-level `vectorStore` value:

```bash
--set vectorStore=chroma
# or
--set vectorStore=qdrant
```

The ingestion and search subcharts also need matching backend values:

```bash
--set rag-ingestion.rag.vectorStore=qdrant \
--set rag-search.rag.vectorStore=qdrant
```

ChromaDB is exposed internally as `rag-vectordb-chroma:8000`; Qdrant is exposed as `rag-vectordb-qdrant:6333` (HTTP) and `:6334` (gRPC). Persistence, image, resource, and storage-class settings are configured at the parent level under `chroma` and `qdrant`.

## Install the platform

```bash
helm upgrade --install rag-platform ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set rag-parser.enabled=true \
  --set rag-ingestion.enabled=true \
  --set rag-search.enabled=true \
  --set vectorStore=qdrant \
  --set rag-parser.rag.pdfParser=docling \
  --set rag-ingestion.rag.framework=haystack \
  --set rag-ingestion.rag.vectorStore=qdrant \
  --set rag-search.rag.framework=haystack \
  --set rag-search.rag.vectorStore=qdrant
```

The parser chart owns Git synchronization and PDF parsing. The ingestion chart fetches parsed page text from the parser, chunks it, creates embeddings, and writes to the selected vector database. The search chart consumes the indexed chunk corpus and serves question-answer requests.

Keep the framework, vector store, embedding model, embedding dimension, and collection settings consistent between ingestion and search.

## Configure images

```bash
--set rag-parser.image.repository=ashishkumar256/rag-parser \
--set rag-parser.image.tag=1 \
--set rag-ingestion.image.repository=ashishkumar256/rag-ingestion \
--set rag-ingestion.image.tag=7 \
--set rag-search.image.repository=ashishkumar256/rag-search \
--set rag-search.image.tag=6
```

## Git repository and parser configuration

The parser chart defaults to the runbooks in `ashishkumar256/rag`, branch `dev`. Override `rag-parser.runbooks.repository`, `rag-parser.runbooks.ref`, or `rag-parser.runbooks.existingSecret` for another repository or private Git credentials.

Supported parser values are `pymupdf4llm`, `docling`, and `pymupdf`. Header and footer clipping margins are configured with `rag-parser.rag.pdfHeaderMargin` and `rag-parser.rag.pdfFooterMargin`.

## Install application charts independently

```bash
helm upgrade --install rag-parser ./charts/rag-platform/charts/rag-parser -n ai --create-namespace
helm upgrade --install rag-ingestion ./charts/rag-platform/charts/rag-ingestion -n ai
helm upgrade --install rag-search ./charts/rag-platform/charts/rag-search -n ai
```

When installing application charts independently, configure the external parser, ingestion API, and vector database endpoints accordingly. The parent chart's vector database templates are not included in standalone subchart installs.

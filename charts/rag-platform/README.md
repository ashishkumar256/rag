# rag-platform umbrella chart

This chart installs the independent `rag-parser`, `rag-ingestion`, and `rag-search` charts as local Helm dependencies.

## Prepare dependencies

Run from the repository root:

```bash
helm dependency update ./charts/rag-platform
```

## Enable dependencies at runtime

All three dependencies are disabled by default. Enable the required subcharts at installation or upgrade time with `--set`:

```bash
--set rag-parser.enabled=true \\
--set rag-ingestion.enabled=true \\
--set rag-search.enabled=true
```

Each subchart keeps its own application settings. Pass parser, ingestion, and search configuration using their respective dependency value paths.

## Install all three services

```bash
helm upgrade --install rag-platform ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set rag-parser.rag.pdfParser=docling \
  --set rag-ingestion.rag.framework=haystack \
  --set rag-ingestion.rag.vectorStore=qdrant \
  --set rag-search.rag.framework=haystack \
  --set rag-search.rag.vectorStore=qdrant \
  --set rag-search.credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

The parser chart owns Git synchronization and PDF parsing. The ingestion chart fetches parsed page text from the parser, chunks it, creates embeddings, and writes to ChromaDB or Qdrant. The search chart consumes the indexed chunk corpus and serves question-answer requests.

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

## Enable or disable services

Each dependency has an independent `enabled` flag. The normal pipeline requires all three services. Disabling parser requires an already available parser API; disabling ingestion requires an already available ingestion API and vector store.

## Install charts independently

```bash
helm upgrade --install rag-parser ./charts/rag-parser -n ai --create-namespace
helm upgrade --install rag-ingestion ./charts/rag-ingestion -n ai
helm upgrade --install rag-search ./charts/rag-search -n ai
```

When installing independently, ensure the service names and URLs in the downstream chart values point to the upstream service.

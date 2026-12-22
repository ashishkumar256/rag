# rag-platform umbrella chart

This chart installs the independent `rag-ingestion` and `rag-search` charts as local Helm dependencies.

## Prepare dependencies

Run from the repository root:

```bash
helm dependency update ./charts/rag-platform
```

This packages the two local charts into `charts/rag-platform/charts/`.

## Install both services

```bash
helm upgrade --install rag-platform ./charts/rag-platform \
  --namespace ai \
  --create-namespace \
  --set rag-ingestion.rag.framework=haystack \
  --set rag-ingestion.rag.vectorStore=qdrant \
  --set rag-ingestion.rag.pdfParser=docling \
  --set rag-search.rag.framework=haystack \
  --set rag-search.rag.vectorStore=qdrant \
  --set rag-search.credentials.groqApiKey='YOUR_GROQ_API_KEY'
```

The ingestion and search subcharts must use matching framework, vector store, embedding model, embedding dimension, and collection settings.

## Configure images

```bash
--set rag-ingestion.image.repository=ashishkumar256/rag-ingestion \
--set rag-ingestion.image.tag=6 \
--set rag-search.image.repository=ashishkumar256/rag-search \
--set rag-search.image.tag=6
```

## Enable or disable a service

```bash
# Install only ingestion
helm upgrade --install rag-platform ./charts/rag-platform \
  --namespace ai --create-namespace \
  --set rag-search.enabled=false

# Install only search (requires an already available ingestion endpoint
# and vector database configured in rag-search values)
helm upgrade --install rag-platform ./charts/rag-platform \
  --namespace ai \
  --set rag-ingestion.enabled=false
```

## Install independently

You can still install either subchart directly:

```bash
helm upgrade --install rag-ingestion ./charts/rag-ingestion -n ai --create-namespace
helm upgrade --install rag-search ./charts/rag-search -n ai
```

The umbrella chart does not replace or remove the standalone charts.

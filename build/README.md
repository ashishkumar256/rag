# Runbook RAG server

A FastAPI RAG service for the PDF runbooks in this repository. It uses LangChain for PDF loading and chunking, FastEmbed for embeddings, ChromaDB for cosine-based vector search, BM25 for keyword search, reciprocal-rank fusion for hybrid retrieval, and Groq for answer generation.

## Request flow

1. The `git-sync` sidecar checks out the configured Git branch into a shared volume.
2. The API loads PDF pages with PyPDFLoader and splits them into overlapping chunks.
3. FastEmbed creates embeddings and stores chunks plus source metadata in ChromaDB.
4. A question is retrieved through semantic vector search and BM25 keyword search.
5. Reciprocal-rank fusion combines both ranked result sets.
6. Groq generates an answer using only retrieved context. The response includes source filename, page number and excerpts.

## Build

```bash
docker build -t rag-server:1.0.0 ./rag-server
```

## Deploy to Kubernetes

Create the Groq key Secret in the target namespace:

```bash
kubectl create secret generic rag-groq \
  --from-literal=GROQ_API_KEY='<your-groq-api-key>'
```

Install the chart from the repository root:

```bash
helm upgrade --install runbooks-rag ./charts/rag-server \
  --set image.repository='<your-image-repository>' \
  --set image.tag='1.0.0'
```

The chart deploys the API, a persistent single-replica ChromaDB StatefulSet, and a git-sync sidecar configured to track the `dev` branch. Push the API image to a registry accessible by the cluster before installing.

For a private Git repository, create a Kubernetes Secret with `GITSYNC_USERNAME` and `GITSYNC_PASSWORD` keys, then set `runbooks.existingSecret` to its name.

## API

### Health

`GET /health`

### List indexed documents

`GET /documents`

### Rebuild the index

`POST /index`

### Ask a question

`POST /ask`

```json
{
  "question": "How do I troubleshoot an EKS Gateway API deployment?",
  "top_k": 5
}
```

Example response shape:

```json
{
  "answer": " ... [07_AWS_EKS_Ingress_GatewayAPI_AwsLBController.pdf, page 12]",
  "sources": [
    {
      "file": "07_AWS_EKS_Ingress_GatewayAPI_AwsLBController.pdf",
      "page": 12,
      "excerpt": "..."
    }
  ]
}
```

## Configuration

See `charts/rag-server/values.yaml`. Do not commit the Groq API key to Git or put it in Helm values. The default embedding model is downloaded by FastEmbed on first use; allow outbound access to the model source or pre-populate the model cache in production.

## Operational notes

- The first index may take several minutes depending on PDF count, CPU and model download time.
- The sync sidecar checks the `dev` branch every 60 seconds. The API checks for changed PDF content every five minutes and rebuilds the index when it detects changes.
- ChromaDB uses cosine distance. Retrieval uses ranking rather than presenting raw distances as similarity percentages.
- BM25 is rebuilt in API memory during each indexing pass. Run one API replica for this initial deployment; multi-replica deployments should use a shared sparse index or a dedicated retrieval service.
- The API currently returns source excerpts and references but does not expose raw Chroma scores.


## Select the RAG framework

Set `RAG_FRAMEWORK` to `langchain-core` (default) or `haystack`. The Helm chart exposes the same setting as `rag.framework`:

```bash
helm upgrade --install runbooks-rag ./charts --set rag.framework=haystack
```

Both implementations use the same FastEmbed model, Chroma collection, BM25 + reciprocal-rank fusion retrieval, Groq model, and API response format. Only the selected backend is imported at application startup.


## Select the vector database

Set `VECTOR_STORE=chroma` or `VECTOR_STORE=qdrant`. The Helm chart exposes this as `rag.vectorStore` and deploys only the selected database:

```bash
helm upgrade --install runbooks-rag ./charts --set rag.vectorStore=qdrant
```

Qdrant uses the configured collection and cosine distance. The default embedding dimension is 384 for `BAAI/bge-small-en-v1.5`; update `rag.embeddingDim` if you change to a model with a different vector size.

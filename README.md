# Runbook RAG

A Kubernetes-deployable Retrieval-Augmented Generation (RAG) API for querying PDF runbooks.

## Components

- **FastAPI** — question-answer API and indexing lifecycle.
- **Selectable RAG backend** — LangChain Core or Haystack, selected using `RAG_FRAMEWORK`.
- **FastEmbed** — local embeddings using `BAAI/bge-small-en-v1.5`.
- **ChromaDB** — persistent vector store using cosine distance.
- **BM25 + reciprocal-rank fusion** — hybrid keyword and semantic retrieval.
- **Groq** — answer generation grounded in retrieved runbook context.
- **PDF parsing** — PyMuPDF4LLM (layout-aware), Docling, or PyMuPDF with configurable margins.
- **Helm + git-sync** — deploy the API and ChromaDB, and keep runbooks synced from this branch.

## Choose a RAG backend

The Helm value defaults to LangChain Core:

```yaml
rag:
  framework: langchain-core
```

To use Haystack instead:

```yaml
rag:
  framework: haystack
```

Or override it during installation:

```bash
helm upgrade --install runbooks-rag ./charts \
  --set rag.framework=haystack
```

The API reads the same `RAG_FRAMEWORK` environment variable. Supported values are `langchain-core` and `haystack`. Only the selected backend is imported and initialized. Both backend dependencies are included in the image so switching does not require a different image.

Both backends share PDF extraction, chunking, the API contract, the embedding model, Chroma collection, BM25 retrieval, reciprocal-rank fusion, and Groq answer generation. Each backend uses its own framework integrations for vector indexing/retrieval and LLM invocation.

## Quick start

1. Build and push the API image:

   ```bash
   docker build -t <registry>/rag-server:1.1.0 ./build
   docker push <registry>/rag-server:1.1.0
   ```

2. Create the Groq Secret:

   ```bash
   kubectl create secret generic rag-groq --from-literal=GROQ_API_KEY='<your-key>'
   ```

3. Install:

   ```bash
   helm upgrade --install runbooks-rag ./charts \
     --set image.repository='<registry>/rag-server' \
     --set image.tag='1.1.0' \
     --set rag.framework=langchain-core
   ```

4. Forward the API port and ask a question:

   ```bash
   kubectl port-forward svc/runbooks-rag-rag-server 8000:8000
   curl -X POST http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"How do I troubleshoot an EKS Gateway API deployment?","top_k":5}'
   ```

The `/health` endpoint reports the selected framework. See `build/README.md` for API and operational details.


## Select the vector database

The default is ChromaDB. Select Qdrant by changing the independent Helm value:

```yaml
rag:
  framework: langchain-core # or haystack
  vectorStore: qdrant       # or chroma
```

Or override it at install/upgrade time:

```bash
helm upgrade --install runbooks-rag ./charts --set rag.vectorStore=qdrant
```

The chart deploys only the selected vector database. Both ChromaDB and Qdrant use persistent volume claims. The application receives `VECTOR_STORE=chroma|qdrant`; Qdrant is available at the in-cluster service on port 6333. The configured embedding dimension defaults to 384 for `BAAI/bge-small-en-v1.5`.

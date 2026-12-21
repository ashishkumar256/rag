# Runbook RAG

This branch contains the PDF runbooks under `runbooks/` and a Kubernetes-deployable RAG service under `rag-server/`.

## Components

- **FastAPI + LangChain** — PDF loading, chunking and question-answer API.
- **FastEmbed** — local embedding generation using `BAAI/bge-small-en-v1.5`.
- **ChromaDB** — persistent vector store using cosine distance.
- **BM25 + reciprocal-rank fusion** — hybrid keyword and semantic retrieval.
- **Groq** — answer generation grounded in retrieved runbook context.
- **Helm + git-sync** — deploy the API and ChromaDB, and keep the runbooks synced from this branch.

## Quick start

1. Build and push the API image:

   ```bash
   docker build -t <registry>/rag-server:1.0.0 ./rag-server
   docker push <registry>/rag-server:1.0.0
   ```

2. Create the Groq Secret:

   ```bash
   kubectl create secret generic rag-groq --from-literal=GROQ_API_KEY='<your-key>'
   ```

3. Install:

   ```bash
   helm upgrade --install runbooks-rag ./charts/rag-server \
     --set image.repository='<registry>/rag-server' \
     --set image.tag='1.0.0'
   ```

4. Forward the API port and ask a question:

   ```bash
   kubectl port-forward svc/runbooks-rag-rag-server 8000:8000
   curl -X POST http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"How do I troubleshoot an EKS Gateway API deployment?","top_k":5}'
   ```

See [rag-server/README.md](rag-server/README.md) for API details and operational notes, and [charts/rag-server/values.yaml](charts/rag-server/values.yaml) for Helm configuration.

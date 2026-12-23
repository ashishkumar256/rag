"""LangChain Core implementation of the runbook RAG backend."""

import hashlib
import os
from typing import Any

import chromadb
from qdrant_client.http.models import Distance
from langchain_qdrant import QdrantVectorStore
from fastembed import TextEmbedding
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from rank_bm25 import BM25Okapi


class FastEmbedAdapter(Embeddings):
    """Expose FastEmbed through the LangChain Core Embeddings interface."""

    def __init__(self, model_name: str):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class RAGBackend:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.embeddings = FastEmbedAdapter(config["embedding_model"])
        self.vectorstore = self._create_vectorstore()
        self.bm25: BM25Okapi | None = None
        self.documents: list[Document] = []

    def _create_vectorstore(self):
        if self.config["vector_store"] == "chroma":
            client = chromadb.HttpClient(
                host=self.config["chroma_host"], port=self.config["chroma_port"]
            )
            return Chroma(
                client=client,
                collection_name=self.config["collection"],
                embedding_function=self.embeddings,
                collection_metadata={"hnsw:space": "cosine"},
            )
        try:
            return QdrantVectorStore.from_existing_collection(
                embedding=self.embeddings,
                url=self.config["qdrant_url"],
                collection_name=self.config["qdrant_collection"],
                distance=Distance.COSINE,
            )
        except Exception as exc:
            print(f"Qdrant collection is not ready yet: {exc}", flush=True)
            return None

    def index_documents(self, documents: list[Document]) -> None:
        if self.config["vector_store"] == "chroma":
            try:
                self.vectorstore.delete_collection()
            except Exception:
                pass
            self.vectorstore = self._create_vectorstore()
            if documents:
                ids = [doc.metadata["chunk_id"] for doc in documents]
                self.vectorstore.add_documents(documents, ids=ids)
        elif documents:
            self.vectorstore = QdrantVectorStore.from_documents(
                documents,
                embedding=self.embeddings,
                url=self.config["qdrant_url"],
                collection_name=self.config["qdrant_collection"],
                force_recreate=True,
                distance=Distance.COSINE,
            )
        else:
            self.vectorstore = None
        self.documents = []
        self.bm25 = None

    def refresh_vectorstore(self) -> None:
        self.vectorstore = self._create_vectorstore()

    def load_corpus(self, items: list[dict[str, Any]]) -> None:
        """Load persisted chunk text from rag-store for BM25 retrieval."""
        self.documents = [
            Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
            for item in items
        ]
        tokenized = [doc.page_content.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def retrieve(self, question: str, top_k: int) -> list[Document]:
        if self.vectorstore is None:
            self.vectorstore = self._create_vectorstore()
        semantic = self.vectorstore.similarity_search(question, k=max(top_k * 3, 15)) if self.vectorstore else []
        keyword: list[Document] = []
        if self.bm25:
            scores = self.bm25.get_scores(question.lower().split())
            indexes = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            keyword = [self.documents[i] for i in indexes[: max(top_k * 3, 15)]]
        return _rrf([semantic, keyword], top_k)

    def generate_answer(self, question: str, documents: list[Document]) -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system", self.config["system_prompt"]),
            ("human", "Question: {question}\n\nRunbook context:\n{context}"),
        ])
        context = _format_context(documents)
        llm = ChatGroq(
            model=self.config["groq_model"],
            api_key=os.environ["GROQ_API_KEY"],
            temperature=0,
        )
        result = (prompt | llm).invoke({"question": question, "context": context})
        return str(result.content)


def _rrf(rankings: list[list[Document]], top_k: int, rank_constant: int = 60) -> list[Document]:
    scores: dict[str, float] = {}
    by_id: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            doc_id = doc.metadata.get("chunk_id") or hashlib.sha256(doc.page_content.encode()).hexdigest()
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank_constant + rank)
            by_id[doc_id] = doc
    return [by_id[key] for key in sorted(scores, key=scores.get, reverse=True)[:top_k]]


def _format_context(documents: list[Document]) -> str:
    return "\n\n".join(
        f"[{doc.metadata.get('source_file')} page {int(doc.metadata.get('page', 0)) + 1}]\n{doc.page_content}"
        for doc in documents
    )

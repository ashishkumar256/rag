"""LangChain Core implementation of the runbook RAG backend."""

import hashlib
import os
from typing import Any

import chromadb
from qdrant_client.http.models import Distance
from langchain_qdrant import QdrantVectorStore
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from rank_bm25 import BM25Okapi
from common.qdrant_hybrid import qdrant_hybrid_search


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
        self.reranker = None

    def initialize_reranker(self) -> None:
        """Load and smoke-test the mandatory Search reranker in this process."""
        if not self.config.get("reranker_enabled", False):
            raise RuntimeError("RERANKER_ENABLED must be true for the Search service")
        model_name = self.config["reranker_model"]
        print(f"Loading reranker model: {model_name}", flush=True)
        model = TextCrossEncoder(model_name=model_name)
        test_scores = list(model.rerank(
            "reranker initialization check",
            ["This is a reranker initialization check."],
        ))
        if len(test_scores) != 1:
            raise RuntimeError("Reranker validation returned an unexpected number of scores")
        self.reranker = model

    def _rerank_candidates(self, question: str, candidates: list[Any]) -> None:
        model = self.reranker
        if model is None:
            raise RuntimeError("Reranker is not ready")
        try:
            scores = list(model.rerank(question, [doc.page_content for doc in candidates]))
            if len(scores) != len(candidates):
                raise RuntimeError("Reranker returned an unexpected number of scores")
            for doc, score in zip(candidates, scores):
                doc.metadata["reranker_score"] = float(score)
            candidates.sort(
                key=lambda doc: doc.metadata["reranker_score"], reverse=True
            )
        except Exception as exc:
            self.reranker = None
            raise RuntimeError("Reranker inference failed; Search is temporarily unavailable") from exc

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

    def index_documents(self, documents: list[Document], recreate: bool = False) -> None:
        if self.config["vector_store"] == "chroma":
            if recreate:
                try:
                    self.vectorstore.delete_collection()
                except Exception:
                    pass
                self.vectorstore = self._create_vectorstore()
            if documents:
                ids = [doc.metadata["chunk_id"] for doc in documents]
                self.vectorstore.add_documents(documents, ids=ids)
        elif documents:
            ids = [doc.metadata["chunk_id"] for doc in documents]
            if self.vectorstore is None:
                # Create the collection if it does not exist, but never wipe an
                # existing collection during a normal ingestion/restart.
                self.vectorstore = QdrantVectorStore.from_documents(
                    documents,
                    embedding=self.embeddings,
                    url=self.config["qdrant_url"],
                    collection_name=self.config["qdrant_collection"],
                    force_recreate=False,
                    distance=Distance.COSINE,
                    ids=ids,
                )
            else:
                self.vectorstore.add_documents(documents, ids=ids)
        elif recreate:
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
        limit = max(top_k * 3, 15)
        if self.config["vector_store"] == "qdrant":
            query_vector = self.embeddings.embed_query(question)
            dense_points, keyword_points = qdrant_hybrid_search(
                self.config["qdrant_url"],
                self.config["qdrant_collection"],
                query_vector,
                question,
                limit,
            )
            semantic = [_qdrant_document(point, "vector_score") for point in dense_points]
            keyword = [_qdrant_document(point, "bm25_score") for point in keyword_points]
            candidates = _rrf([semantic, keyword], limit)
            if candidates:
                self._rerank_candidates(question, candidates)
            return candidates[:top_k]

        if self.vectorstore is None:
            self.vectorstore = self._create_vectorstore()
        semantic: list[Document] = []
        if self.vectorstore:
            for doc, score in self.vectorstore.similarity_search_with_relevance_scores(question, k=limit):
                doc.metadata["vector_score"] = float(score)
                semantic.append(doc)

        keyword: list[Document] = []
        if self.bm25:
            scores = self.bm25.get_scores(question.lower().split())
            indexes = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            for index in indexes[:limit]:
                doc = self.documents[index]
                doc.metadata["bm25_score"] = float(scores[index])
                keyword.append(doc)

        # Keep a wider RRF candidate pool; the cross-encoder then refines its order.
        candidates = _rrf([semantic, keyword], limit)
        if candidates:
            self._rerank_candidates(question, candidates)
        return candidates[:top_k]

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



def _qdrant_document(point: dict[str, Any], score_field: str) -> Document:
    payload = point.get("payload") or {}
    metadata = dict(payload.get("meta") or {})
    metadata.setdefault("chunk_id", metadata.get("chunk_id") or payload.get("id") or str(point.get("id")))
    metadata[score_field] = float(point.get("score", 0.0))
    return Document(page_content=payload.get("content") or "", metadata=metadata)


def _rrf(rankings: list[list[Document]], top_k: int, rank_constant: int = 60) -> list[Document]:
    scores: dict[str, float] = {}
    by_id: dict[str, Document] = {}
    score_details: dict[str, dict[str, float | None]] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            doc_id = doc.metadata.get("chunk_id") or hashlib.sha256(doc.page_content.encode()).hexdigest()
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank_constant + rank)
            if doc_id not in by_id:
                by_id[doc_id] = doc
                score_details[doc_id] = {"vector_score": None, "bm25_score": None}
            for field in ("vector_score", "bm25_score"):
                if field in doc.metadata:
                    score_details[doc_id][field] = float(doc.metadata[field])
    results = []
    for doc_id in sorted(scores, key=scores.get, reverse=True)[:top_k]:
        by_id[doc_id].metadata.update(score_details[doc_id])
        by_id[doc_id].metadata["rrf_score"] = scores[doc_id]
        results.append(by_id[doc_id])
    return results


def _format_context(documents: list[Document]) -> str:
    return "\n\n".join(
        f"[{doc.metadata.get('source_file')} page {int(doc.metadata.get('page', 0)) + 1}]\n{doc.page_content}"
        for doc in documents
    )

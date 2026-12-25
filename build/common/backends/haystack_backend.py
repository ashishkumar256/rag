"""Haystack implementation of the runbook RAG backend."""

import hashlib
from typing import Any

import chromadb
from fastembed.rerank.cross_encoder import TextCrossEncoder
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from haystack import Document as HaystackDocument
from haystack.document_stores.types import DuplicatePolicy
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from haystack_integrations.components.embedders.fastembed import (
    FastembedDocumentEmbedder,
    FastembedTextEmbedder,
)
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.document_stores.chroma import ChromaDocumentStore
from rank_bm25 import BM25Okapi
from common.qdrant_hybrid import qdrant_hybrid_search


class RAGBackend:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.client = chromadb.HttpClient(
            host=config["chroma_host"], port=config["chroma_port"]
        ) if config["vector_store"] == "chroma" else None
        self.store = self._create_store()
        self.document_embedder = None
        self.query_embedder = None
        if config.get("service_role") == "store":
            self.document_embedder = FastembedDocumentEmbedder(model=config["embedding_model"])
            self.document_embedder.warm_up()
        else:
            self.query_embedder = FastembedTextEmbedder(model=config["embedding_model"])
            self.query_embedder.warm_up()
        self.retriever = (
            ChromaEmbeddingRetriever(document_store=self.store)
            if config["vector_store"] == "chroma"
            else QdrantEmbeddingRetriever(document_store=self.store)
        )
        self.bm25: BM25Okapi | None = None
        self.documents: list[HaystackDocument] = []
        self.generator = None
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
            scores = list(model.rerank(question, [doc.content for doc in candidates]))
            if len(scores) != len(candidates):
                raise RuntimeError("Reranker returned an unexpected number of scores")
            for doc, score in zip(candidates, scores):
                doc.meta["reranker_score"] = float(score)
            candidates.sort(
                key=lambda doc: doc.meta["reranker_score"], reverse=True
            )
        except Exception as exc:
            self.reranker = None
            raise RuntimeError("Reranker inference failed; Search is temporarily unavailable") from exc

    def _create_store(self):
        if self.config["vector_store"] == "chroma":
            return ChromaDocumentStore(
                host=self.config["chroma_host"],
                port=self.config["chroma_port"],
                collection_name=self.config["collection"],
                distance_function="cosine",
            )
        return QdrantDocumentStore(
            url=self.config["qdrant_url"],
            index=self.config["qdrant_collection"],
            embedding_dim=self.config["embedding_dim"],
            recreate_index=False,
            similarity="cosine",
            wait_result_from_api=True,
        )

    def index_documents(self, documents: list[Any], recreate: bool = False) -> None:
        if recreate:
            if self.config["vector_store"] == "chroma":
                try:
                    self.client.delete_collection(self.config["collection"])
                except Exception:
                    pass
                self.store = self._create_store()
                self.retriever = ChromaEmbeddingRetriever(document_store=self.store)
            else:
                self.store = QdrantDocumentStore(
                    url=self.config["qdrant_url"],
                    index=self.config["qdrant_collection"],
                    embedding_dim=self.config["embedding_dim"],
                    recreate_index=True,
                    similarity="cosine",
                    wait_result_from_api=True,
                )
                self.retriever = QdrantEmbeddingRetriever(document_store=self.store)
        haystack_docs = [
            HaystackDocument(
                id=doc.metadata["chunk_id"],
                content=doc.page_content,
                meta=dict(doc.metadata),
            )
            for doc in documents
        ]
        if haystack_docs:
            embedded = self.document_embedder.run(documents=haystack_docs)["documents"]
            self.store.write_documents(embedded, policy=DuplicatePolicy.OVERWRITE)
        self.documents = []
        self.bm25 = None

    def refresh_vectorstore(self) -> None:
        self.store = self._create_store()
        self.retriever = (
            ChromaEmbeddingRetriever(document_store=self.store)
            if self.config["vector_store"] == "chroma"
            else QdrantEmbeddingRetriever(document_store=self.store)
        )

    def load_corpus(self, items: list[dict[str, Any]]) -> None:
        """Load persisted chunk text from rag-store for BM25 retrieval."""
        self.documents = [
            HaystackDocument(
                id=item.get("metadata", {}).get("chunk_id"),
                content=item["page_content"],
                meta=dict(item.get("metadata", {})),
            )
            for item in items
        ]
        tokenized = [doc.content.lower().split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized) if tokenized else None

    def retrieve(self, question: str, top_k: int) -> list[HaystackDocument]:
        query_embedding = self.query_embedder.run(text=question)["embedding"]
        limit = max(top_k * 3, 15)
        if self.config["vector_store"] == "qdrant":
            dense_points, keyword_points = qdrant_hybrid_search(
                self.config["qdrant_url"],
                self.config["qdrant_collection"],
                query_embedding,
                question,
                limit,
            )
            semantic = [_qdrant_document(point, "vector_score") for point in dense_points]
            keyword = [_qdrant_document(point, "bm25_score") for point in keyword_points]
            candidates = _rrf([semantic, keyword], limit)
            if candidates:
                self._rerank_candidates(question, candidates)
            return candidates[:top_k]

        semantic = self.retriever.run(
            query_embedding=query_embedding, top_k=limit
        )["documents"] if self.store.count_documents() else []
        # Qdrant payloads may not contain every chunk metadata field.
        # Enrich semantic results from the full ingestion corpus by stable chunk ID,
        # rather than relying on the document also appearing in BM25's top results.
        corpus_by_id = {doc.id: doc for doc in self.documents if doc.id}
        for doc in semantic:
            corpus_doc = corpus_by_id.get(doc.id)
            if corpus_doc is not None:
                for key, value in corpus_doc.meta.items():
                    doc.meta.setdefault(key, value)
            if doc.score is not None:
                doc.meta["vector_score"] = float(doc.score)

        keyword: list[HaystackDocument] = []
        if self.bm25:
            scores = self.bm25.get_scores(question.lower().split())
            indexes = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            for index in indexes[:limit]:
                doc = self.documents[index]
                doc.meta["bm25_score"] = float(scores[index])
                keyword.append(doc)

        # Keep a wider RRF candidate pool; the cross-encoder then refines its order.
        candidates = _rrf([semantic, keyword], limit)
        if candidates:
            self._rerank_candidates(question, candidates)
        return candidates[:top_k]

    def generate_answer(self, question: str, documents: list[HaystackDocument]) -> str:
        context = "\n\n".join(
            f"[{doc.meta.get('source_file')} page {int(doc.meta.get('page', 0)) + 1}]\n{doc.content}"
            for doc in documents
        )
        messages = [
            ChatMessage.from_system(self.config["system_prompt"]),
            ChatMessage.from_user(f"Question: {question}\n\nRunbook context:\n{context}"),
        ]
        if self.generator is None:
            self.generator = OpenAIChatGenerator(
                api_key=Secret.from_env_var("GROQ_API_KEY"),
                api_base_url="https://api.groq.com/openai/v1",
                model=self.config["groq_model"],
                generation_kwargs={"temperature": 0},
            )
        result = self.generator.run(messages=messages)
        return result["replies"][0].text



def _qdrant_document(point: dict[str, Any], score_field: str) -> HaystackDocument:
    payload = point.get("payload") or {}
    metadata = dict(payload.get("meta") or {})
    metadata.setdefault("chunk_id", metadata.get("chunk_id") or payload.get("id") or str(point.get("id")))
    metadata[score_field] = float(point.get("score", 0.0))
    return HaystackDocument(
        id=str(point.get("id") or metadata["chunk_id"]),
        content=payload.get("content") or "",
        meta=metadata,
    )


def _rrf(rankings: list[list[HaystackDocument]], top_k: int, rank_constant: int = 60) -> list[HaystackDocument]:
    scores: dict[str, float] = {}
    by_id: dict[str, HaystackDocument] = {}
    score_details: dict[str, dict[str, float | None]] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            doc_id = doc.id or hashlib.sha256(doc.content.encode()).hexdigest()
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank_constant + rank)
            if doc_id not in by_id:
                by_id[doc_id] = doc
                score_details[doc_id] = {"vector_score": None, "bm25_score": None}
            else:
                # Merge metadata from the other retrieval path. Vector-store
                # payloads may omit fields that are present in the BM25 corpus.
                for key, value in doc.meta.items():
                    by_id[doc_id].meta.setdefault(key, value)
            for field in ("vector_score", "bm25_score"):
                if field in doc.meta:
                    score_details[doc_id][field] = float(doc.meta[field])
    results = []
    for doc_id in sorted(scores, key=scores.get, reverse=True)[:top_k]:
        by_id[doc_id].meta.update(score_details[doc_id])
        by_id[doc_id].meta["rrf_score"] = scores[doc_id]
        results.append(by_id[doc_id])
    return results



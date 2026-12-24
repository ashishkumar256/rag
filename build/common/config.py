import os

SYSTEM_PROMPT = (
    "Answer only from the supplied context. Keep answers concise and direct: "
    "usually 1 sentence or up to 2 short steps when a procedure is needed. "
    "Include only details needed to answer the question; avoid repetition, lengthy "
    "explanations, and unnecessary background. Preserve important technical details, "
    "commands, warnings, constraints, and inline source citations in the format "
    "[filename, page N]. If the context does not contain the answer, say so. "
    "Never invent commands, settings, or page references."
)

def get_backend_config(service_role: str) -> dict:
    collection = os.getenv("CHROMA_COLLECTION", "eks_runbooks")
    return {
        "service_role": service_role,
        "embedding_model": os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        "vector_store": os.getenv("VECTOR_STORE", "chroma").strip().lower(),
        "chroma_host": os.getenv("CHROMA_HOST", "chroma"),
        "chroma_port": int(os.getenv("CHROMA_PORT", "8000")),
        "collection": collection,
        "qdrant_url": os.getenv("QDRANT_URL", "http://qdrant:6333"),
        "qdrant_collection": os.getenv("QDRANT_COLLECTION", collection),
        "embedding_dim": int(os.getenv("EMBEDDING_DIM", "384")),
        "reranker_enabled": os.getenv("RERANKER_ENABLED", "false").strip().lower() in {"1", "true", "yes"},
        "reranker_model": os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        "groq_model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "system_prompt": SYSTEM_PROMPT,
    }

def get_framework() -> str:
    return os.getenv("RAG_FRAMEWORK", "langchain-core").strip().lower()

def get_vector_store() -> str:
    return os.getenv("VECTOR_STORE", "chroma").strip().lower()

def validate_backend_settings() -> None:
    framework = get_framework()
    vector_store = get_vector_store()
    if framework not in {"langchain-core", "haystack"}:
        raise ValueError(f"Unsupported RAG_FRAMEWORK={framework!r}; use 'langchain-core' or 'haystack'")
    if vector_store not in {"chroma", "qdrant"}:
        raise ValueError(f"Unsupported VECTOR_STORE={vector_store!r}; use 'chroma' or 'qdrant'")

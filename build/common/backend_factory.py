from common.config import get_backend_config, get_framework, validate_backend_settings

def create_backend(service_role: str):
    validate_backend_settings()
    if get_framework() == "langchain-core":
        from common.backends.langchain_backend import RAGBackend
    else:
        from common.backends.haystack_backend import RAGBackend
    # The backend's internal role selects document vs query embedding initialization.
    backend_role = "store" if service_role in {"ingestion", "embedder"} else "search"
    return RAGBackend(get_backend_config(backend_role))

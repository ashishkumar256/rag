"""Qdrant-native dense + BM25 retrieval helpers (Qdrant >= 1.20)."""

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def _request(base_url: str, path: str, method: str = "POST", payload: dict | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Qdrant {method} {path} failed ({exc.code}): {detail}") from exc


def bm25_index_ready(base_url: str, collection: str) -> bool:
    """Return whether the collection has BM25 scoring enabled on its content field."""
    try:
        info = _request(base_url, f"/collections/{collection}", method="GET")
    except Exception:
        return False
    schema = info.get("result", {}).get("payload_schema", {})
    current = schema.get("content", {})
    params = current.get("params", {}) if isinstance(current, dict) else {}
    return bool(params.get("scoring")) if isinstance(params, dict) else False


def ensure_bm25_index(base_url: str, collection: str) -> None:
    """Create/upgrade the content text index using existing payloads; no point rewrite."""
    info = _request(base_url, f"/collections/{collection}", method="GET")
    schema = info.get("result", {}).get("payload_schema", {})
    current = schema.get("content", {})
    params = current.get("params", {}) if isinstance(current, dict) else {}
    scoring = params.get("scoring") if isinstance(params, dict) else None
    if current and scoring:
        return
    _request(
        base_url,
        f"/collections/{collection}/index?wait=true",
        method="PUT",
        payload={
            "field_name": "content",
            "field_schema": {
                "type": "text",
                "tokenizer": "word",
                "lowercase": True,
                "scoring": {"type": "bm25"},
            },
        },
    )


def qdrant_hybrid_search(
    base_url: str,
    collection: str,
    query_vector: list[float],
    question: str,
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return dense and BM25 ranked Qdrant points with their native scores."""
    encoded_collection = urllib.parse.quote(collection, safe="")
    dense = _request(
        base_url,
        f"/collections/{encoded_collection}/points/query",
        payload={
            "query": query_vector,
            "limit": limit,
            "with_payload": True,
            "with_vector": False,
        },
    ).get("result", {}).get("points", [])
    keyword = _request(
        base_url,
        f"/collections/{encoded_collection}/points/query",
        payload={
            "query": {"text": question},
            "using": "content",
            "limit": limit,
            "with_payload": True,
            "with_vector": False,
        },
    ).get("result", {}).get("points", [])
    return dense, keyword

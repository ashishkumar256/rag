"""Valkey-backed durable checkpoint helpers shared by RAG services."""
import json
import os
from functools import lru_cache
from redis import Redis


@lru_cache(maxsize=1)
def client() -> Redis:
    redis_client = Redis.from_url(
        os.getenv("REDIS_URL", "redis://rag-valkey:6379/0"),
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=5,
        health_check_interval=30,
    )
    redis_client.ping()
    return redis_client


def checkpoint(service: str, run_id: str, item_id: str, state: str, **details) -> None:
    redis_client = client()
    key = f"rag:checkpoint:{service}:{run_id}"
    redis_client.hset(key, item_id, json.dumps({"state": state, **details}, sort_keys=True, default=str))
    redis_client.expire(key, int(os.getenv("CHECKPOINT_TTL_SECONDS", "7776000")))
    redis_client.set(f"rag:checkpoint:{service}:latest", run_id)


def checkpoint_done(service: str, run_id: str, item_id: str) -> bool:
    raw = client().hget(f"rag:checkpoint:{service}:{run_id}", item_id)
    if not raw:
        return False
    try:
        return json.loads(raw).get("state") == "completed"
    except (TypeError, ValueError):
        return False


def checkpoint_status(service: str) -> dict:
    redis_client = client()
    run_id = redis_client.get(f"rag:checkpoint:{service}:latest")
    if not run_id:
        return {"service": service, "run_id": None, "items": {}}
    items = redis_client.hgetall(f"rag:checkpoint:{service}:{run_id}")
    return {"service": service, "run_id": run_id, "items": {k: json.loads(v) for k, v in items.items()}}


def checkpoint_store_ready() -> bool:
    try:
        return bool(client().ping())
    except Exception:
        return False

"""
vultr_vector_store.py

Manages Vultr Serverless Inference's hosted vector store: creating a
collection per jurisdiction, and uploading the rule corpus into it as files
so the RAG chat completion endpoint can retrieve against it directly on
Vultr's infrastructure (rather than our own local keyword search).

Uses the documented REST endpoints:
  POST /v1/vector_store                       - create a collection
  GET  /v1/vector_store                        - list collections
  POST /v1/vector_store/{collection_id}/files  - upload a file (multipart)
  GET  /v1/vector_store/{collection_id}/files  - list files in a collection
"""

import os
import requests

VULTR_BASE = "https://api.vultrinference.com/v1"
VULTR_API_KEY = os.environ.get("VULTR_API_KEY")
_TIMEOUT = 30


def _headers():
    return {"Authorization": f"Bearer {VULTR_API_KEY}"}


def is_configured() -> bool:
    return bool(VULTR_API_KEY)


def list_collections() -> list[dict]:
    resp = requests.get(f"{VULTR_BASE}/vector_store", headers=_headers(), timeout=_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, list):
        return data
    return data.get("collections") or data.get("data") or []


def find_collection_by_name(name: str) -> dict | None:
    for c in list_collections():
        if c.get("name") == name:
            return _extract_collection({"collection": c})
    return None


def _extract_collection(data: dict) -> dict:
    """Vultr's create response may wrap the object under a 'collection' key,
    or return it flat. Handle both, and normalize the id under 'id'."""
    obj = data.get("collection", data) if isinstance(data, dict) else data
    if "id" not in obj:
        for key in ("collection_id", "vector_store_id", "uuid"):
            if key in obj:
                obj["id"] = obj[key]
                break
    return obj


def create_collection(name: str) -> dict:
    resp = requests.post(
        f"{VULTR_BASE}/vector_store",
        headers={**_headers(), "Content-Type": "application/json"},
        json={"name": name},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    raw = resp.json()
    print(f"[vultr_vector_store] create_collection raw response: {raw}")
    return _extract_collection(raw)


def get_or_create_collection(name: str) -> dict:
    existing = find_collection_by_name(name)
    if existing:
        return existing
    return create_collection(name)


def upload_file(collection_id: str, filepath: str) -> dict:
    with open(filepath, "rb") as f:
        resp = requests.post(
            f"{VULTR_BASE}/vector_store/{collection_id}/files",
            headers=_headers(),
            files={"file": (os.path.basename(filepath), f)},
            timeout=_TIMEOUT,
        )
    resp.raise_for_status()
    return resp.json()


def list_files(collection_id: str) -> list[dict]:
    resp = requests.get(
        f"{VULTR_BASE}/vector_store/{collection_id}/files", headers=_headers(), timeout=_TIMEOUT
    )
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, list):
        return data
    return data.get("files") or data.get("data") or []

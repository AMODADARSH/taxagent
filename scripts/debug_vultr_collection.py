"""
debug_vultr_collection.py

Standalone diagnostic: prints the RAW JSON Vultr returns when creating and
listing a vector store collection, so we can see the exact field names their
API uses instead of guessing. Run this and share the printed output.

Usage:
    python -m scripts.debug_vultr_collection
"""

import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

import requests

VULTR_BASE = "https://api.vultrinference.com/v1"
VULTR_API_KEY = os.environ.get("VULTR_API_KEY")


def main():
    if not VULTR_API_KEY:
        print("VULTR_API_KEY not set in .env")
        return

    headers = {"Authorization": f"Bearer {VULTR_API_KEY}", "Content-Type": "application/json"}

    print("=== POST /vector_store (create) ===")
    resp = requests.post(
        f"{VULTR_BASE}/vector_store",
        headers=headers,
        json={"name": "taxagent-debug-test"},
    )
    print("status:", resp.status_code)
    print(json.dumps(resp.json(), indent=2))

    print("\n=== GET /vector_store (list) ===")
    resp2 = requests.get(f"{VULTR_BASE}/vector_store", headers=headers)
    print("status:", resp2.status_code)
    print(json.dumps(resp2.json(), indent=2))


if __name__ == "__main__":
    main()

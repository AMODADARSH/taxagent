"""
setup_vultr_rag.py

One-time setup: creates a Vultr vector store collection per jurisdiction
and uploads each rule as an individual text file, so the RAG chat completion
endpoint can retrieve against them on Vultr's own infrastructure.

Usage:
    python -m scripts.setup_vultr_rag

Requires VULTR_API_KEY to be set (in .env or the environment). Prints the
resulting collection IDs - paste these into your .env as
VULTR_VAT_COLLECTION_ID and VULTR_GST_COLLECTION_ID.
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

from app.tools import vultr_vector_store as vs

RULES_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "rules")

JURISDICTIONS = {
    "vat_eu": ("taxagent-vat-eu", "vat_eu.json"),
    "gst_india": ("taxagent-gst-india", "gst_india.json"),
}


def rule_to_text(rule: dict) -> str:
    return (
        f"Rule ID: {rule['id']}\n"
        f"Title: {rule['title']}\n"
        f"Applies when: {rule.get('condition', 'n/a')}\n"
        f"Rate: {rule.get('rate')}\n\n"
        f"{rule['text']}\n"
    )


def main():
    if not vs.is_configured():
        print("VULTR_API_KEY is not set. Add it to .env first.")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        for jurisdiction, (collection_name, corpus_file) in JURISDICTIONS.items():
            print(f"\n=== {jurisdiction} ===")
            collection = vs.get_or_create_collection(collection_name)
            collection_id = collection.get("id") or collection.get("collection_id")
            print(f"Collection: {collection_name} -> id={collection_id}")

            corpus_path = os.path.join(RULES_DIR, corpus_file)
            with open(corpus_path) as f:
                corpus = json.load(f)

            existing_files = {f.get("filename", f.get("name", "")) for f in vs.list_files(collection_id)}

            for rule in corpus["rules"]:
                fname = f"{rule['id']}.txt"
                if fname in existing_files:
                    print(f"  skip (already uploaded): {fname}")
                    continue
                filepath = os.path.join(tmpdir, fname)
                with open(filepath, "w") as f:
                    f.write(rule_to_text(rule))
                vs.upload_file(collection_id, filepath)
                print(f"  uploaded: {fname}")

            print(f"\nSet in .env:  {'VULTR_VAT_COLLECTION_ID' if jurisdiction == 'vat_eu' else 'VULTR_GST_COLLECTION_ID'}={collection_id}")


if __name__ == "__main__":
    main()

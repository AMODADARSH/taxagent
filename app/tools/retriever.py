"""
retriever.py

Loads the jurisdiction rule corpus and fetches rule documents by id or by
keyword. The agent calls this more than once per invoice when needed
(multi-hop retrieval): once to fetch the primary matched rule, and again
to pull a related rule (e.g. the fallback rule) when it wants to explain
why a different rule did NOT apply.
"""

import json
import os
from typing import Optional

_RULES_DIR = os.path.join(os.path.dirname(__file__), "..", "rules")

_CACHE = {}


def _load_corpus(jurisdiction: str) -> dict:
    if jurisdiction in _CACHE:
        return _CACHE[jurisdiction]
    filename = "vat_eu.json" if jurisdiction == "vat_eu" else "gst_india.json"
    path = os.path.join(_RULES_DIR, filename)
    with open(path, "r") as f:
        corpus = json.load(f)
    _CACHE[jurisdiction] = corpus
    return corpus


def get_rule_by_id(jurisdiction: str, rule_id: str) -> Optional[dict]:
    corpus = _load_corpus(jurisdiction)
    for rule in corpus["rules"]:
        if rule["id"] == rule_id:
            return rule
    return None


def search_rules(jurisdiction: str, keywords: list[str], top_k: int = 3) -> list[dict]:
    """Simple keyword-overlap retrieval over rule title + text. Acts as the
    'retrieve more than once when needed' step for exploratory lookups
    (e.g. when the agent wants to see if any other rule might also apply)."""
    corpus = _load_corpus(jurisdiction)
    scored = []
    lowered_keywords = [k.lower() for k in keywords]
    for rule in corpus["rules"]:
        haystack = (rule["title"] + " " + rule["text"] + " " + rule.get("condition", "")).lower()
        score = sum(1 for kw in lowered_keywords if kw in haystack)
        if score > 0:
            scored.append((score, rule))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [rule for _, rule in scored[:top_k]]


def all_rules(jurisdiction: str) -> list[dict]:
    return _load_corpus(jurisdiction)["rules"]

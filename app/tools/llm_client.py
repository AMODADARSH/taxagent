"""
llm_client.py

Wraps Vultr Serverless Inference's OpenAI-compatible chat completions
endpoint (https://api.vultrinference.com/v1/chat/completions).

This is where the agent's "core reasoning" happens per the hackathon brief:
given the retrieved rule text + the calculator tool's verified numbers, the
LLM synthesizes the natural-language finding and the memo's executive
summary. It never invents the number itself — the rate_engine tool already
computed that deterministically; the LLM's job is to explain and prioritize,
grounded in the citations it's given.

Falls back to a plain templated string if VULTR_API_KEY isn't set or the
call fails, so the rest of the app keeps working without network access
(useful for local dev / demoing offline).
"""

import os
import requests

VULTR_API_URL = "https://api.vultrinference.com/v1/chat/completions"
VULTR_API_KEY = os.environ.get("VULTR_API_KEY")
VULTR_MODEL = os.environ.get("VULTR_MODEL", "llama-3.3-70b-instruct-fp8")

_TIMEOUT_SECONDS = 20


def is_configured() -> bool:
    return bool(VULTR_API_KEY)


def _call_vultr(messages: list[dict], max_tokens: int = 300) -> str | None:
    if not VULTR_API_KEY:
        return None
    try:
        resp = requests.post(
            VULTR_API_URL,
            headers={
                "Authorization": f"Bearer {VULTR_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": VULTR_MODEL,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.2,
            },
            timeout=_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[llm_client] Vultr call failed, falling back to template: {e}")
        return None


def explain_finding(invoice: dict, result: dict, citations: list[dict]) -> str | None:
    """Ask Vultr to write the per-invoice finding narrative, grounded strictly
    in the tool-verified numbers and retrieved citation text (never asked to
    invent a rate itself)."""
    citation_block = "\n".join(f"- [{c['rule_id']}] {c['text']}" for c in citations) or "none"
    system = (
        "You are a precise indirect-tax compliance assistant. You are given a tool-verified "
        "expected rate/amount and supporting rule citations. Write a 2-3 sentence finding "
        "explaining the result to a finance reviewer. Never state a rate or amount other than "
        "the ones given to you. Do not repeat citation IDs verbatim in prose; refer to them naturally. "
        "Write plain prose only: no markdown headers, no bold/asterisks, no bullet points."
    )
    user = (
        f"Invoice: {invoice.get('invoice_id')}\n"
        f"Declared rate: {result.get('declared_rate')}, Expected rate (tool-verified): {result.get('expected_rate')}\n"
        f"Amount delta: {result.get('amount_delta')}\n"
        f"Status: {result.get('status')}\n"
        f"Supporting rules:\n{citation_block}\n\n"
        "Write the finding narrative now."
    )
    return _call_vultr(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=180,
    )


def executive_summary(memo: dict) -> str | None:
    """Ask Vultr to write a short executive summary rolling up the whole batch,
    for the top of the escalation memo."""
    s = memo["summary"]
    flagged_ids = [f["invoice_id"] for f in memo["findings"] if f["status"] == "flagged"]
    system = (
        "You are a tax compliance agent producing an executive summary for a finance lead. "
        "Be concise, concrete, and only use the numbers given to you. "
        "Write plain prose only: no markdown headers, no bold/asterisks, no bullet points."
    )
    user = (
        f"Jurisdiction: {memo['jurisdiction']}\n"
        f"Total invoices audited: {s['total_invoices']}\n"
        f"Flagged: {s['flagged']} ({', '.join(flagged_ids) if flagged_ids else 'none'})\n"
        f"Needs manual review: {s['needs_manual_review']}\n"
        f"Verified OK: {s['ok']}\n"
        f"Net tax exposure delta: {s['net_tax_exposure_delta']}\n\n"
        "Write a 3-4 sentence executive summary for the top of the compliance memo."
    )
    return _call_vultr(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=220,
    )

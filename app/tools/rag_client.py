"""
rag_client.py

Calls Vultr Serverless Inference's RAG chat completion endpoint
(POST /v1/chat/completions/RAG), which retrieves relevant context from a
hosted vector store collection and grounds the model's answer in it -
Vultr's own infrastructure doing the retrieval step, not our local JSON
keyword search.
"""

import os
import requests

VULTR_API_URL = "https://api.vultrinference.com/v1/chat/completions/RAG"
VULTR_API_KEY = os.environ.get("VULTR_API_KEY")
VULTR_MODEL = os.environ.get("VULTR_MODEL", "llama-3.3-70b-instruct-fp8")
_TIMEOUT = 25


def is_configured() -> bool:
    return bool(VULTR_API_KEY)


def rag_chat(collection_id: str, messages: list[dict], max_tokens: int = 300) -> str | None:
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
                "collection": collection_id,
                "model": VULTR_MODEL,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.2,
            },
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[rag_client] Vultr RAG call failed, falling back: {e}")
        return None


def naive_single_shot(collection_id: str, invoice: dict) -> dict | None:
    """A plain retrieve-then-answer call: no pre-computed tool verification,
    no pre-identified governing rule - just hand the invoice to the RAG
    endpoint and ask it to figure out the rate itself. This is what a naive
    single-call RAG agent would produce, used as a before/after comparison
    against our multi-step tool-verified pipeline."""
    system = (
        "You are a tax compliance assistant. Given an invoice, determine what tax rate should "
        "apply and whether the declared rate is correct. Answer in 2-3 sentences, plain prose, "
        "no markdown."
    )
    user = (
        f"Invoice: {invoice.get('invoice_id')}\n"
        f"Seller country: {invoice.get('seller_country', invoice.get('buyer_country'))}\n"
        f"Buyer country: {invoice.get('buyer_country')}\n"
        f"Buyer type: {invoice.get('buyer_type', 'n/a')}\n"
        f"Buyer VAT ID: {invoice.get('buyer_vat_id', 'n/a')}\n"
        f"Category: {invoice.get('category')}\n"
        f"Net amount: {invoice.get('net_amount')}\n"
        f"Declared rate: {invoice.get('vat_rate_applied', invoice.get('gst_rate_applied'))}\n"
        f"Declared tax charged: {invoice.get('vat_charged', invoice.get('gst_charged'))}\n\n"
        "What rate should apply, and is the declared rate correct?"
    )
    answer = rag_chat(
        collection_id,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=180,
    )
    if answer is None:
        return None
    return {"answer": answer, "method": "single-call RAG, no independent tool verification"}


def explain_finding_rag(collection_id: str, invoice: dict, result: dict, matched_rule: dict | None = None) -> str | None:
    """Ask the RAG endpoint to explain a finding, retrieving supporting rule
    text from the hosted vector store rather than our local corpus copy.

    Critically, we tell it which rule our calculator tool already verified
    as governing this invoice (matched_rule), so the model explains THAT
    rule rather than guessing from whatever chunks its own retrieval
    surfaces - retrieval is used for supporting/additional context, not as
    the sole source of which rule applies.
    """
    governing_rule_block = (
        f"Rule ID: {matched_rule['id']}\nRule text: {matched_rule['text']}"
        if matched_rule
        else "Not pre-identified - determine the governing rule from the retrieved collection."
    )
    system = (
        "You are a precise indirect-tax compliance assistant. A calculation tool has ALREADY "
        "determined the governing rule and verified the numbers below - your job is only to "
        "explain the finding to a finance reviewer in 2-3 sentences, grounded in that governing "
        "rule (pull in extra supporting context from the collection only if it helps explain "
        "why, never to override the given rule or numbers). "
        "Write plain prose only: no markdown headers, no bold/asterisks, no bullet points."
    )
    user = (
        f"Invoice: {invoice.get('invoice_id')}, category: {invoice.get('category')}\n"
        f"Governing rule (tool-verified, do not contradict):\n{governing_rule_block}\n\n"
        f"Declared rate: {result.get('declared_rate')}\n"
        f"Tool-verified expected rate: {result.get('expected_rate')}\n"
        f"Amount delta: {result.get('amount_delta')}\n"
        f"Status: {result.get('status')}\n\n"
        "Write the finding narrative now, in plain prose, no markdown."
    )
    return rag_chat(
        collection_id,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=200,
    )

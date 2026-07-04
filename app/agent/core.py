"""
core.py

The Enterprise Tax Compliance Agent.

This is deliberately NOT a single retrieve-then-answer call. For every invoice
it runs a multi-step loop:

  1. PLAN      - classify the invoice's scenario (domestic / cross-border,
                 B2B / B2C, export, etc.) to decide what needs checking.
  2. RETRIEVE  - pull the primary rule document that should govern this
                 scenario from the jurisdiction corpus. If the declared rate
                 doesn't match, retrieve AGAIN (multi-hop) to fetch related
                 rules and explain the discrepancy with more context.
  3. TOOL CALL - independently recompute the expected rate via the
                 authoritative rate_engine (never trust a single lookup for
                 a number that has legal/financial consequences).
  4. CROSS-CHECK - compare the invoice's declared rate/amount against the
                 tool's verified rate.
  5. ESCALATE  - produce a structured, cited finding: what's wrong (if
                 anything), why, which rule supports it, and a confidence
                 score.

Finally all per-invoice findings are rolled up into a single escalation
memo, mirroring the finance covenant-monitoring example in the brief.
"""

from typing import Literal
from app.tools import rate_engine, retriever, llm_client, rag_client
import os

Jurisdiction = Literal["vat_eu", "gst_india"]

_COLLECTION_ENV = {
    "vat_eu": "VULTR_VAT_COLLECTION_ID",
    "gst_india": "VULTR_GST_COLLECTION_ID",
}


def _collection_id_for(jurisdiction: str) -> str | None:
    return os.environ.get(_COLLECTION_ENV.get(jurisdiction, ""))


def _classify_scenario(jurisdiction: str, invoice: dict) -> dict:
    """PLAN step: derive high-level facts used to decide what to check."""
    if jurisdiction == "vat_eu":
        seller = invoice.get("seller_country", "FR")
        buyer = invoice.get("buyer_country", "")
        return {
            "is_domestic": buyer == seller,
            "is_cross_border_eu": buyer != seller and buyer in rate_engine.EU_COUNTRIES,
            "is_export_outside_eu": buyer != seller and buyer not in rate_engine.EU_COUNTRIES,
            "is_business": invoice.get("buyer_type") == "business",
        }
    else:  # gst_india
        return {
            "is_export": invoice.get("buyer_country") != "IN",
            "is_registered_buyer": invoice.get("buyer_registered", False),
            "category": invoice.get("category", ""),
        }


def _keywords_for_scenario(jurisdiction: str, invoice: dict, scenario: dict) -> list[str]:
    kws = [invoice.get("category", "")]
    if jurisdiction == "vat_eu":
        if scenario.get("is_export_outside_eu"):
            kws.append("export")
        if scenario.get("is_cross_border_eu"):
            kws += ["reverse charge", "cross-border"]
        if scenario.get("is_domestic"):
            kws.append("domestic")
    else:
        if scenario.get("is_export"):
            kws.append("export")
        kws.append("slab")
    return [k for k in kws if k]


def analyze_invoice(jurisdiction: Jurisdiction, invoice: dict, use_llm: bool = True, include_naive_comparison: bool = False) -> dict:
    trace = []

    # 1. PLAN
    scenario = _classify_scenario(jurisdiction, invoice)
    trace.append(f"PLAN: classified scenario as {scenario}")

    # 2. RETRIEVE (first pass, based on plan)
    keywords = _keywords_for_scenario(jurisdiction, invoice, scenario)
    primary_hits = retriever.search_rules(jurisdiction, keywords, top_k=2)
    trace.append(f"RETRIEVE: searched local corpus for keywords {keywords} -> found {[h['id'] for h in primary_hits]}")

    # 3. TOOL CALL - independent authoritative calculation
    if jurisdiction == "vat_eu":
        result = rate_engine.compute_expected_vat(invoice)
        declared_rate = invoice.get("vat_rate_applied")
        declared_amount = invoice.get("vat_charged")
    else:
        result = rate_engine.compute_expected_gst(invoice)
        declared_rate = invoice.get("gst_rate_applied")
        declared_amount = invoice.get("gst_charged")

    matched_rule = retriever.get_rule_by_id(jurisdiction, result["matched_rule_id"])
    trace.append(f"TOOL CALL: rate_engine computed expected_rate={result['expected_rate']} via rule {result['matched_rule_id']} (independent of any LLM)")

    # 2b. RETRIEVE AGAIN (multi-hop) if there's a mismatch - fetch extra
    # context to explain WHY, not just flag a number difference.
    followup_hits = []
    mismatch = (
        result["expected_rate"] is not None
        and declared_rate is not None
        and abs(result["expected_rate"] - declared_rate) > 1e-6
    )
    if mismatch:
        followup_hits = retriever.search_rules(
            jurisdiction, keywords + ["registration", "threshold"], top_k=2
        )
        trace.append(f"RETRIEVE (multi-hop, triggered by mismatch): searched again -> found {[h['id'] for h in followup_hits]}")

    # 4. CROSS-CHECK
    net_amount = invoice.get("net_amount", 0)
    if result["expected_rate"] is not None:
        expected_amount = round(net_amount * result["expected_rate"], 2)
        amount_delta = round((declared_amount or 0) - expected_amount, 2)
    else:
        expected_amount = None
        amount_delta = None
    trace.append(f"CROSS-CHECK: declared_rate={declared_rate} vs expected_rate={result['expected_rate']} -> amount_delta={amount_delta}")

    # 5. Confidence scoring - lower when the expected rate itself is
    # ambiguous (e.g. OSS destination-country lookup) rather than a hard mismatch.
    if result["expected_rate"] is None:
        confidence = 0.45
        status = "needs_manual_review"
    elif mismatch:
        confidence = 0.9 if result["is_special_case"] else 0.97
        status = "flagged"
    else:
        confidence = 0.98
        status = "ok"

    citations = []
    if matched_rule:
        citations.append({"rule_id": matched_rule["id"], "title": matched_rule["title"], "text": matched_rule["text"]})
    for hit in followup_hits:
        if hit["id"] != (matched_rule or {}).get("id"):
            citations.append({"rule_id": hit["id"], "title": hit["title"], "text": hit["text"]})

    trace.append(f"ESCALATE: status={status}, confidence={confidence}")

    finding = {
        "invoice_id": invoice.get("invoice_id"),
        "status": status,
        "declared_rate": declared_rate,
        "expected_rate": result["expected_rate"],
        "declared_amount": declared_amount,
        "expected_amount": expected_amount,
        "amount_delta": amount_delta,
        "reasoning": result["reasoning"],
        "reasoning_source": "template",
        "confidence": confidence,
        "citations": citations,
        "scenario": scenario,
        "agent_trace": trace,
    }

    # Reasoning layer, tiered with graceful fallback:
    #   1. Vultr RAG chat completion against the hosted vector store collection
    #      (retrieval happens on Vultr's infrastructure, not locally)
    #   2. Plain Vultr chat completion, grounded in our locally-retrieved citations
    #   3. Deterministic template string (always available, no network needed)
    if use_llm:
        collection_id = _collection_id_for(jurisdiction)
        if collection_id and rag_client.is_configured():
            narrated = rag_client.explain_finding_rag(collection_id, invoice, finding, matched_rule=matched_rule)
            if narrated:
                finding["reasoning"] = narrated
                finding["reasoning_source"] = "vultr_rag"
                trace.append("REASONING: Vultr RAG call, anchored on tool-verified governing rule (not left to guess)")

        if finding["reasoning_source"] == "template" and llm_client.is_configured():
            narrated = llm_client.explain_finding(invoice, finding, citations)
            if narrated:
                finding["reasoning"] = narrated
                finding["reasoning_source"] = "vultr_llm"
                trace.append("REASONING: Vultr chat completion, grounded in locally-retrieved citations")

        if include_naive_comparison and collection_id and rag_client.is_configured():
            finding["naive_comparison"] = rag_client.naive_single_shot(collection_id, invoice)

    return finding


def run_batch(jurisdiction: Jurisdiction, invoices: list[dict], use_llm: bool = True, include_naive_comparison: bool = False) -> dict:
    findings = [
        analyze_invoice(jurisdiction, inv, use_llm=use_llm, include_naive_comparison=include_naive_comparison)
        for inv in invoices
    ]

    flagged = [f for f in findings if f["status"] == "flagged"]
    needs_review = [f for f in findings if f["status"] == "needs_manual_review"]
    ok = [f for f in findings if f["status"] == "ok"]

    total_delta = round(sum(f["amount_delta"] for f in flagged if f["amount_delta"] is not None), 2)

    memo = {
        "jurisdiction": jurisdiction,
        "summary": {
            "total_invoices": len(findings),
            "flagged": len(flagged),
            "needs_manual_review": len(needs_review),
            "ok": len(ok),
            "net_tax_exposure_delta": total_delta,
        },
        "findings": findings,
    }

    memo["executive_summary"] = None
    memo["executive_summary_source"] = "none"
    if use_llm and llm_client.is_configured():
        summary_text = llm_client.executive_summary(memo)
        if summary_text:
            memo["executive_summary"] = summary_text
            memo["executive_summary_source"] = "vultr_llm"

    return memo

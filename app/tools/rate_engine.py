"""
rate_engine.py

This is the agent's "calculator tool" — an independent, deterministic source of
truth for what rate SHOULD apply to a given invoice, given its facts. The agent
does not trust the LLM's judgment alone for the number; it calls this tool to
verify, exactly like the finance-covenant example in the brief re-verifies a
ratio with a calculation tool instead of taking the retrieved text on faith.

Returns a structured result: expected_rate, matched_rule_id, and a short
human-readable reasoning trace, for both VAT (EU) and GST (India) jurisdictions.
"""

from typing import Optional, TypedDict


class RateResult(TypedDict):
    expected_rate: Optional[float]
    matched_rule_id: str
    reasoning: str
    is_special_case: bool


EU_COUNTRIES = {"FR", "DE", "IT", "ES", "NL", "BE", "PT", "IE", "AT", "PL", "SE", "FI", "DK"}


def _looks_like_valid_vat_id(vat_id: Optional[str]) -> bool:
    if not vat_id:
        return False
    vat_id = vat_id.strip().upper()
    if len(vat_id) < 4:
        return False
    country_prefix = vat_id[:2]
    rest = vat_id[2:]
    return country_prefix.isalpha() and country_prefix in EU_COUNTRIES and rest.isalnum() and rest.isdigit()


def compute_expected_vat(invoice: dict) -> RateResult:
    seller_country = invoice.get("seller_country", "FR")
    buyer_country = invoice.get("buyer_country", "")
    buyer_type = invoice.get("buyer_type", "consumer")
    category = invoice.get("category", "")
    buyer_vat_id = invoice.get("buyer_vat_id")
    annual_cross_border = invoice.get("annual_cross_border_sales_eur", 0)

    is_domestic = buyer_country == seller_country
    is_cross_border_eu = (not is_domestic) and (buyer_country in EU_COUNTRIES)
    is_outside_eu = (not is_domestic) and (buyer_country not in EU_COUNTRIES)
    is_business = buyer_type == "business"
    has_valid_id = _looks_like_valid_vat_id(buyer_vat_id)

    # Export outside EU -> zero-rated
    if is_outside_eu:
        return RateResult(
            expected_rate=0.0,
            matched_rule_id="VAT-EXPORT-NONEU",
            reasoning=f"Buyer country {buyer_country} is outside the EU, so this export is zero-rated.",
            is_special_case=True,
        )

    # Cross-border EU B2B
    if is_cross_border_eu and is_business:
        if has_valid_id:
            return RateResult(
                expected_rate=0.0,
                matched_rule_id="VAT-REVERSE-CHARGE-B2B-EU",
                reasoning="Cross-border EU B2B supply with a valid buyer VAT ID triggers the reverse charge mechanism (0% on supplier invoice).",
                is_special_case=True,
            )
        else:
            return RateResult(
                expected_rate=0.20,
                matched_rule_id="VAT-INVALID-VATID-FALLBACK",
                reasoning="Cross-border EU B2B supply but buyer VAT ID is missing or invalid, so reverse charge cannot apply; domestic standard rate is charged instead.",
                is_special_case=True,
            )

    # Cross-border EU B2C
    if is_cross_border_eu and not is_business:
        if annual_cross_border > 10000:
            return RateResult(
                expected_rate=None,  # depends on destination country's own rate table; flagged for manual OSS rate lookup
                matched_rule_id="VAT-DISTANCE-SELLING-OSS",
                reasoning=f"Cross-border B2C sales into {buyer_country} exceed the EUR 10,000 OSS threshold; VAT must be charged at the destination country's rate via OSS, not the seller's domestic rate.",
                is_special_case=True,
            )
        # under threshold -> seller's domestic rate rules still apply by category
        return _domestic_category_rate(category, note="Under EUR 10,000 cross-border threshold, domestic rate rules still apply.")

    # Domestic (France) -> category-based rate
    return _domestic_category_rate(category)


def _domestic_category_rate(category: str, note: str = "") -> RateResult:
    reduced_10 = {"restaurant", "transport", "renovation_services"}
    reduced_055 = {"food", "books", "medical_equipment"}
    super_reduced = {"newspapers", "medicines_reimbursable"}

    if category in reduced_10:
        rule_id = "VAT-REDUCED-FR-10"
        rate = 0.10
    elif category in reduced_055:
        rule_id = "VAT-REDUCED-FR-055"
        rate = 0.055
    elif category in super_reduced:
        rule_id = "VAT-SUPER-REDUCED-FR"
        rate = 0.021
    else:
        rule_id = "VAT-STD-FR"
        rate = 0.20

    reasoning = f"Category '{category}' maps to French domestic VAT rate {rate*100:.2f}%."
    if note:
        reasoning += f" {note}"
    return RateResult(expected_rate=rate, matched_rule_id=rule_id, reasoning=reasoning, is_special_case=False)


def compute_expected_gst(invoice: dict) -> RateResult:
    buyer_country = invoice.get("buyer_country", "IN")
    category = invoice.get("category", "")
    declared_hsn = invoice.get("declared_hsn", "")

    if buyer_country != "IN":
        return RateResult(
            expected_rate=0.0,
            matched_rule_id="GST-EXPORT-ZERO-RATED",
            reasoning=f"Buyer country {buyer_country} is outside India, so this is a zero-rated export supply under GST.",
            is_special_case=True,
        )

    slab_5 = {"food_staples", "transport_services"}
    slab_12 = {"processed_food", "business_class_travel"}
    slab_28 = {"luxury_goods", "automobiles", "tobacco"}

    if category in slab_5:
        rule_id, rate = "GST-REDUCED-5", 0.05
    elif category in slab_12:
        rule_id, rate = "GST-REDUCED-12", 0.12
    elif category in slab_28:
        rule_id, rate = "GST-LUXURY-28", 0.28
    else:
        rule_id, rate = "GST-STD-18", 0.18

    reasoning = f"Category '{category}' maps to GST slab {rate*100:.0f}% (HSN/SAC on file: {declared_hsn})."
    return RateResult(expected_rate=rate, matched_rule_id=rule_id, reasoning=reasoning, is_special_case=False)

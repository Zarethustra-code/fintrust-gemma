"""Gemma analyst narrative — grounded prose over the finished report.

The deterministic pipeline already produces the two scores, the risk level, the
flags and the templated ``explanation``. This module adds *only prose*: a short
2-4 sentence analyst summary. It builds a **facts block** from the finished report
(:func:`build_narrative_facts`) and hands only that to the Gemma backend, so the
model has nothing to hallucinate from. Output is length-bounded; anything out of
range is dropped and the deterministic explanation stands alone.

Nothing here changes any score or the explanation.
"""

from __future__ import annotations

import logging
from typing import Optional

from config import narrative_enabled
from gemma.client import GemmaBackend, get_gemma_client
from models.response import FinTrustReport

logger = logging.getLogger("fintrust.narrative")

_MIN_CHARS = 30
_MAX_CHARS = 900


def _derive_strengths(report: FinTrustReport) -> list[str]:
    """A few grounded positive signals from the computed metrics (no invention)."""
    m = report.metrics
    strengths: list[str] = []
    if m.operating_cash_flow is not None and m.operating_cash_flow > 0:
        strengths.append("positive operating cash flow")
    if m.current_ratio is not None and m.current_ratio >= 1.5:
        strengths.append(f"healthy current ratio ({m.current_ratio:.2f})")
    if m.net_profit_margin is not None and m.net_profit_margin > 5:
        strengths.append(f"profitable ({m.net_profit_margin:.0f}% net margin)")
    if m.debt_to_equity is not None and m.debt_to_equity < 1.0:
        strengths.append(f"conservative leverage (D/E {m.debt_to_equity:.2f})")
    if m.debt_service_coverage_ratio is not None and m.debt_service_coverage_ratio >= 1.5:
        strengths.append(f"strong debt-service coverage ({m.debt_service_coverage_ratio:.2f})")
    return strengths


def build_narrative_facts(report: FinTrustReport) -> dict:
    """Extract the grounded facts block the narrative is written from."""
    return {
        "business_name": report.business.name,
        "risk_level": report.risk_level.value,
        "credit_risk_score": int(report.credit_risk_score),
        "business_health_score": (
            int(report.business_health_score) if report.business_health_score is not None else None
        ),
        "confidence": report.data_quality.confidence.value,
        "data_completeness_pct": round(report.data_quality.completeness * 100),
        "top_flags": [f.message for f in sorted(report.flags, key=lambda x: x.points, reverse=True)[:3]],
        "strengths": _derive_strengths(report),
        "recommendation": report.recommendation.decision,
        "missing_field_count": len(report.data_quality.missing_fields),
    }


def _sanitize(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    collapsed = " ".join(str(text).split())
    length = len(collapsed)
    if length < _MIN_CHARS or length > _MAX_CHARS:
        logger.info("Narrative out of length bounds (%d chars); dropped.", length)
        return None
    return collapsed


def generate_narrative(
    report: FinTrustReport,
    client: Optional[GemmaBackend] = None,
    override: Optional[bool] = None,
) -> Optional[str]:
    """Produce the analyst narrative; None if disabled or unavailable.

    Never raises: any failure degrades to ``None`` so the deterministic report
    stays intact.
    """
    if not narrative_enabled(override):
        return None
    client = client or get_gemma_client()
    try:
        facts = build_narrative_facts(report)
        raw = client.narrate(facts)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Narrative generation failed: %s", exc)
        return None
    return _sanitize(raw)

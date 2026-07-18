"""Hybrid, explainable credit scorer.

Produces two *independent* scores from one profile:

* ``credit_risk_score`` (0 = lower observed risk, 100 = higher) —
      clamp( rule_penalty_total (rules + validated cross-document findings)
           + W_ANOMALY * anomaly_score * completeness_factor
           + W_SUPERVISED * supervised_prob*100 , 0, 100 )
  Rule penalties enter at full strength (confirmed, observed conditions); the ML
  anomaly signal is down-weighted by data completeness and **disabled entirely**
  below ``anomaly_min_completeness`` — too little was observed to trust it.

* ``business_health_score`` (0 = weak, 100 = strong) — a **separate** weighted
  average of observed financial-health dimensions. It is ``None`` (not 50) when no
  health dimension could be observed, so absence of information is never dressed up
  as a mediocre-but-real score. It is NOT ``100 - risk``.

Verdict is INCONCLUSIVE when too little was observed and no confirmed rule fired.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from config import (
    ANOMALY_COMPLETENESS_FLOOR,
    INCONCLUSIVE_COMPLETENESS,
    W_ANOMALY,
    W_SUPERVISED,
    anomaly_min_completeness,
)
from financial.feature_extractor import FeatureSet
from models.financial import FinancialProfile
from models.response import Confidence, FinancialMetrics, Flag, RiskLevel, ScoreBreakdown
from risk import rules as rules_mod
from risk.anomaly_model import AnomalyModel, get_anomaly_model
from risk.supervised_model import SupervisedModel, get_supervised_model


def _confidence(completeness: float) -> Confidence:
    if completeness >= 0.75:
        return Confidence.HIGH
    if completeness >= 0.5:
        return Confidence.MEDIUM
    return Confidence.LOW


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _lin(v: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 0.0
    return _clamp01((v - lo) / (hi - lo))


@dataclass
class ScoringResult:
    credit_risk_score: int
    business_health_score: Optional[int]
    risk_level: RiskLevel
    flags: list[Flag]
    breakdown: ScoreBreakdown
    explanation: str
    data_completeness: float
    confidence: Confidence
    health_components: dict[str, float] = field(default_factory=dict)


def _score_health(metrics: FinancialMetrics) -> tuple[Optional[int], dict[str, float]]:
    """Weighted average of observed health dimensions (0-100), or None if none observed."""
    entries: list[tuple[str, float, float]] = []  # (name, weight, subscore 0-1)

    if metrics.net_profit_margin is not None:
        entries.append(("profitability", 0.22, _lin(metrics.net_profit_margin, 0.0, 15.0)))
    if metrics.current_ratio is not None:
        entries.append(("liquidity", 0.18, _lin(metrics.current_ratio, 1.0, 2.0)))
    if metrics.debt_to_equity is not None:
        entries.append(("leverage", 0.16, 1.0 - _lin(metrics.debt_to_equity, 0.5, 2.5)))
    if metrics.debt_service_coverage_ratio is not None:
        entries.append(("debt_coverage", 0.18, _lin(metrics.debt_service_coverage_ratio, 1.0, 2.0)))
    if metrics.operating_cash_flow is not None and metrics.revenue:
        ocf_margin = metrics.operating_cash_flow / metrics.revenue
        entries.append(("cash_flow", 0.16, _lin(ocf_margin, 0.0, 0.15)))
    elif metrics.cash_flow_coverage is not None:
        entries.append(("cash_flow", 0.16, _lin(metrics.cash_flow_coverage, 0.0, 0.4)))
    if metrics.revenue_growth is not None:
        entries.append(("growth", 0.10, _lin(metrics.revenue_growth, -25.0, 15.0)))

    total_weight = sum(w for _, w, _ in entries)
    if total_weight == 0:
        return None, {}  # nothing observed -> health is unknown, not "50"
    health01 = sum(w * s for _, w, s in entries) / total_weight
    components = {name: round(sub * 100, 1) for name, _, sub in entries}
    return int(round(health01 * 100)), components


class CreditScorer:
    def __init__(
        self,
        anomaly_model: AnomalyModel | None = None,
        supervised_model: SupervisedModel | None = None,
    ) -> None:
        self._anomaly = anomaly_model
        self._supervised = supervised_model

    @property
    def anomaly(self) -> AnomalyModel:
        return self._anomaly or get_anomaly_model()

    @property
    def supervised(self) -> SupervisedModel:
        return self._supervised or get_supervised_model()

    def score(
        self,
        feature_set: FeatureSet,
        metrics: FinancialMetrics,
        profile: FinancialProfile,
        extra_flags: Optional[list[Flag]] = None,
    ) -> ScoringResult:
        # 1) Interpretable rule penalties (full strength) + validated cross-document
        #    findings (already validated deterministically before reaching here).
        flags = rules_mod.evaluate_rules(metrics, profile) + list(extra_flags or [])
        rule_total = rules_mod.total_penalty(flags)

        # 2) Isolation Forest anomaly, down-weighted by completeness and gated off
        #    when too little of the profile was observed to trust it.
        anomaly_score = self.anomaly.score(feature_set.vector)
        completeness = feature_set.data_completeness
        completeness_factor = max(ANOMALY_COMPLETENESS_FLOOR, completeness)
        if completeness < anomaly_min_completeness():
            anomaly_contribution = 0.0
            anomaly_gated = True
        else:
            anomaly_contribution = W_ANOMALY * anomaly_score * completeness_factor
            anomaly_gated = False

        # 3) Optional supervised probability.
        supervised01 = self.supervised.predict_proba(feature_set.vector)
        if supervised01 is None:
            supervised100 = None
            supervised_contribution = 0.0
        else:
            supervised100 = supervised01 * 100.0
            supervised_contribution = W_SUPERVISED * supervised100

        raw_total = rule_total + anomaly_contribution + supervised_contribution
        credit_risk = int(round(max(0.0, min(100.0, raw_total))))

        # 4) Independent business-health score (None when nothing observed).
        health, health_components = _score_health(metrics)

        confidence = _confidence(completeness)
        if completeness < INCONCLUSIVE_COMPLETENESS and not flags:
            risk_level = RiskLevel.INCONCLUSIVE
        else:
            risk_level = RiskLevel.from_score(credit_risk)

        breakdown = ScoreBreakdown(
            rule_penalties=list(flags),
            rule_penalty_total=round(rule_total, 2),
            anomaly_score=round(anomaly_score, 2),
            anomaly_weight=W_ANOMALY,
            anomaly_contribution=round(anomaly_contribution, 2),
            supervised_prob=None if supervised100 is None else round(supervised100, 2),
            supervised_weight=W_SUPERVISED,
            supervised_contribution=round(supervised_contribution, 2),
            data_completeness=round(completeness, 3),
            completeness_factor=round(completeness_factor, 3),
            anomaly_gated=anomaly_gated,
            health_components=health_components,
            raw_total=round(raw_total, 2),
        )

        explanation = self._explain(
            credit_risk, health, risk_level, flags, anomaly_score, anomaly_contribution,
            anomaly_gated, completeness, confidence, feature_set,
        )
        return ScoringResult(
            credit_risk_score=credit_risk,
            business_health_score=health,
            risk_level=risk_level,
            flags=flags,
            breakdown=breakdown,
            explanation=explanation,
            data_completeness=completeness,
            confidence=confidence,
            health_components=health_components,
        )

    @staticmethod
    def _explain(
        credit_risk: int,
        health: Optional[int],
        level: RiskLevel,
        flags: list[Flag],
        anomaly_score: float,
        anomaly_contribution: float,
        anomaly_gated: bool,
        completeness: float,
        confidence: Confidence,
        feature_set: FeatureSet,
    ) -> str:
        health_txt = f"{health}/100" if health is not None else "not computable (insufficient data)"
        parts: list[str] = []
        if level == RiskLevel.INCONCLUSIVE:
            parts.append(
                f"INCONCLUSIVE: only {completeness * 100:.0f}% of the expected financial "
                "features could be established from the documents and no confirmed risk "
                "rule fired, so there is not enough reliable information to classify this "
                "business. A low score here reflects missing data, not verified strength."
            )
        else:
            parts.append(
                f"Credit-risk score {credit_risk}/100 ({level.value}; higher = riskier). "
                f"Business-health score {health_txt} (higher = stronger)."
            )
        if flags:
            top = sorted(flags, key=lambda f: f.points, reverse=True)
            drivers = "; ".join(f"{f.message} (+{f.points:g})" for f in top)
            parts.append(f"Rule-based risk drivers: {drivers}")
        else:
            parts.append("No deterministic risk rules were triggered on the observed data.")
        if anomaly_gated:
            parts.append(
                f"The Isolation Forest rated the profile {anomaly_score:.0f}/100 on unusualness, "
                "but its contribution was disabled because too little of the profile was observed "
                "to trust it."
            )
        else:
            parts.append(
                f"The Isolation Forest rated the profile {anomaly_score:.0f}/100 on how unusual "
                f"it is versus healthy SMEs, adding {anomaly_contribution:.1f} points "
                "(down-weighted by data completeness)."
            )
        if feature_set.imputed_features:
            parts.append(
                f"Data completeness {completeness * 100:.0f}% ({confidence.value} confidence): "
                "the following features were unavailable and imputed to a healthy-SME baseline "
                "(so they did not add risk): " + ", ".join(feature_set.imputed_features) + "."
            )
        return " ".join(parts)

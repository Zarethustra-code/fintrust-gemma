"""Hybrid, explainable credit scorer.

Produces two *independent* scores from one profile:

* ``credit_risk_score`` (0 = lower observed risk, 100 = higher) —
      clamp( rule_penalty_total
           + W_ANOMALY * anomaly_score * completeness_factor
           + W_SUPERVISED * supervised_prob*100 , 0, 100 )
  Rule penalties enter at full strength (confirmed, observed conditions); the ML
  anomaly signal is down-weighted by data completeness so a sparse profile can't
  look risky merely for being sparse.

* ``business_health_score`` (0 = weak, 100 = strong) — a **separate** weighted
  average of observed financial-health dimensions (profitability, liquidity,
  leverage, coverage, cash flow, growth). It is NOT ``100 - risk`` because the two
  measure different things: a data-poor firm can be low-risk-by-absence yet have an
  unknown/weak health picture, and confirmed red flags penalize risk more sharply
  than they erode the health average.

Verdict is INCONCLUSIVE when too little was observed and no confirmed rule fired —
a low score there reflects missing data, not verified safety.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import (
    ANOMALY_COMPLETENESS_FLOOR,
    INCONCLUSIVE_COMPLETENESS,
    W_ANOMALY,
    W_SUPERVISED,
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
    """Linear normalize v from [lo,hi] to [0,1] (clamped)."""
    if hi == lo:
        return 0.0
    return _clamp01((v - lo) / (hi - lo))


@dataclass
class ScoringResult:
    credit_risk_score: int
    business_health_score: int
    risk_level: RiskLevel
    flags: list[Flag]
    breakdown: ScoreBreakdown
    explanation: str
    data_completeness: float
    confidence: Confidence
    health_components: dict[str, float] = field(default_factory=dict)


def _score_health(metrics: FinancialMetrics) -> tuple[int, dict[str, float]]:
    """Weighted average of observed health dimensions (0-100). Missing = excluded."""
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
        return 50, {}  # nothing observed -> neutral, completeness will flag it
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
    ) -> ScoringResult:
        # 1) Interpretable rule penalties (full strength).
        flags = rules_mod.evaluate_rules(metrics, profile)
        rule_total = rules_mod.total_penalty(flags)

        # 2) Isolation Forest anomaly, down-weighted by data completeness.
        anomaly_score = self.anomaly.score(feature_set.vector)
        completeness = feature_set.data_completeness
        completeness_factor = max(ANOMALY_COMPLETENESS_FLOOR, completeness)
        anomaly_contribution = W_ANOMALY * anomaly_score * completeness_factor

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

        # 4) Independent business-health score.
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
            health_components=health_components,
            raw_total=round(raw_total, 2),
        )

        explanation = self._explain(
            credit_risk, health, risk_level, flags, anomaly_score,
            anomaly_contribution, completeness, confidence, feature_set,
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
        health: int,
        level: RiskLevel,
        flags: list[Flag],
        anomaly_score: float,
        anomaly_contribution: float,
        completeness: float,
        confidence: Confidence,
        feature_set: FeatureSet,
    ) -> str:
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
                f"Business-health score {health}/100 (higher = stronger)."
            )
        if flags:
            top = sorted(flags, key=lambda f: f.points, reverse=True)
            drivers = "; ".join(f"{f.message} (+{f.points:g})" for f in top)
            parts.append(f"Rule-based risk drivers: {drivers}")
        else:
            parts.append("No deterministic risk rules were triggered on the observed data.")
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

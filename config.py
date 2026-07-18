"""Central configuration for FinTrust Gemma.

One place for every tunable: Gemma provider settings, upload limits, scoring
weights and — importantly — the financial rule thresholds. Keeping the thresholds
here (rather than scattered across ``risk/rules.py``) makes the prototype's risk
policy auditable at a glance and easy to calibrate.

Nothing in this module imports application code, so it is safe to import from
anywhere without creating cycles. Values that can be overridden per-deployment are
read from the environment; everything else is a documented constant.

NOTE ON STATUS: the thresholds below are *prototype* risk indicators for
decision-support, not regulatory or bank-grade lending criteria. See the
disclaimer surfaced in every report (``DISCLAIMER``).
"""

from __future__ import annotations

import os
from typing import Optional

# --------------------------------------------------------------------------- #
# Gemma 4 provider configuration
# --------------------------------------------------------------------------- #
# Backend selection:
#   * "mock"  (default) — deterministic, offline, no model. Parses the structured
#              demo/test documents by rule. Used by the test-suite and the
#              zero-setup demo. Clearly labelled as synthetic in every output.
#   * "local" — a local Hugging Face / Transformers Gemma checkpoint (needs the
#              optional deps in requirements-gemma.txt + a downloaded model).
#   * "api"   — an external Gemma inference endpoint (OpenAI-compatible /v1/chat
#              or a raw text endpoint) configured via the GEMMA_API_* vars.
VALID_GEMMA_BACKENDS = ("mock", "local", "api")
DEFAULT_GEMMA_BACKEND = "mock"


def gemma_backend() -> str:
    """Resolve GEMMA_BACKEND, falling back to the safe default on junk values."""
    backend = (os.getenv("GEMMA_BACKEND") or DEFAULT_GEMMA_BACKEND).strip().lower()
    if backend not in VALID_GEMMA_BACKENDS:
        return DEFAULT_GEMMA_BACKEND
    return backend


def gemma_model_id() -> str:
    """HF model id (local backend) or the model name sent to the API backend."""
    return (os.getenv("GEMMA_MODEL_ID") or "google/gemma-2-2b-it").strip()


def gemma_api_url() -> Optional[str]:
    url = (os.getenv("GEMMA_API_URL") or "").strip()
    return url or None


def gemma_api_key() -> Optional[str]:
    key = (os.getenv("GEMMA_API_KEY") or "").strip()
    return key or None


def gemma_timeout_seconds() -> float:
    try:
        return float(os.getenv("GEMMA_TIMEOUT_SECONDS", "60"))
    except ValueError:
        return 60.0


def gemma_multimodal_enabled() -> bool:
    """Whether to feed page/photo images directly to a (vision-capable) Gemma model.

    Off by default: only some Gemma checkpoints are multimodal. When off, scanned
    images fall back to OCR/text. Set GEMMA_MULTIMODAL=on with a vision model.
    """
    return (os.getenv("GEMMA_MULTIMODAL", "off").strip().lower() in _NARRATIVE_TRUE)


_NARRATIVE_TRUE = {"on", "true", "1", "yes"}


def narrative_enabled(override: Optional[bool] = None) -> bool:
    """Whether to generate the Gemma analyst narrative.

    A per-request override wins; otherwise follow ``RISK_NARRATIVE`` (default on).
    """
    if override is not None:
        return override
    return os.getenv("RISK_NARRATIVE", "on").strip().lower() in _NARRATIVE_TRUE


# --------------------------------------------------------------------------- #
# Upload limits & file safety
# --------------------------------------------------------------------------- #
def max_upload_size_mb() -> int:
    try:
        return max(1, int(os.getenv("MAX_UPLOAD_SIZE_MB", "15")))
    except ValueError:
        return 15


def max_upload_size_bytes() -> int:
    return max_upload_size_mb() * 1024 * 1024


MAX_FILES_PER_REQUEST = 12

# Extension -> the MIME types we accept for it. Both the extension and the
# sniffed/declared content-type must be consistent with this table.
ALLOWED_EXTENSIONS: dict[str, tuple[str, ...]] = {
    ".pdf": ("application/pdf",),
    ".csv": ("text/csv", "application/csv", "text/plain", "application/vnd.ms-excel"),
    ".xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/zip",
        "application/octet-stream",
    ),
    ".png": ("image/png",),
    ".jpg": ("image/jpeg",),
    ".jpeg": ("image/jpeg",),
    ".txt": ("text/plain",),
}

# Cap on characters of extracted text sent to the model per document (defends
# against oversized/adversarial documents and bounds processing time).
MAX_DOC_TEXT_CHARS = 40_000

# --------------------------------------------------------------------------- #
# Scoring weights (transparent hybrid model)
# --------------------------------------------------------------------------- #
# credit_risk_score = rule_penalty_total
#                   + W_ANOMALY * anomaly_score * completeness_factor
#                   + W_SUPERVISED * supervised_prob*100   (0 if no model)
# clamped to [0, 100]. Higher = riskier.
W_ANOMALY = 0.30
W_SUPERVISED = 0.30

# The anomaly contribution is scaled by data completeness but never below this
# floor — a sparse profile still carries *some* anomaly signal.
ANOMALY_COMPLETENESS_FLOOR = 0.35

# Below this completeness the anomaly signal is DISABLED entirely (gated to 0):
# too little of the profile was observed to trust an "unusualness" judgement, so
# we don't let it move the score at all. Configurable.
def anomaly_min_completeness() -> float:
    try:
        return float(os.getenv("ANOMALY_MIN_COMPLETENESS", "0.30"))
    except ValueError:
        return 0.30

# Below this completeness AND with no confirmed rule fired, we have observed too
# little to responsibly classify: verdict is INCONCLUSIVE, never a soothing "LOW".
INCONCLUSIVE_COMPLETENESS = 0.45

# Risk-level score bands (higher score = riskier).
RISK_LOW_MAX = 30      # score < 30            -> LOW
RISK_MEDIUM_MAX = 60   # 30 <= score < 60      -> MEDIUM ; >= 60 -> HIGH

# --------------------------------------------------------------------------- #
# Financial rule thresholds  (single source of truth for the rule engine)
# --------------------------------------------------------------------------- #
# Each entry: (threshold, risk_points, severity). The rule engine in
# risk/rules.py reads these; nothing else defines a threshold. Severity is one of
# LOW / MEDIUM / HIGH and drives UI emphasis only (points drive the score).
RULE_THRESHOLDS: dict[str, dict] = {
    "negative_operating_cash_flow": {"threshold": 0.0, "points": 18.0, "severity": "HIGH"},
    "current_ratio_below_1": {"threshold": 1.0, "points": 14.0, "severity": "HIGH"},
    "quick_ratio_below_0_8": {"threshold": 0.8, "points": 10.0, "severity": "MEDIUM"},
    "debt_to_equity_above_2": {"threshold": 2.0, "points": 14.0, "severity": "HIGH"},
    "dscr_below_1": {"threshold": 1.0, "points": 16.0, "severity": "HIGH"},
    "net_loss": {"threshold": 0.0, "points": 12.0, "severity": "MEDIUM"},
    "revenue_decline_gt_25pct": {"threshold": -25.0, "points": 12.0, "severity": "MEDIUM"},
    "overdue_invoice_ratio_gt_30pct": {"threshold": 30.0, "points": 10.0, "severity": "MEDIUM"},
    "expenses_exceed_revenue": {"threshold": 100.0, "points": 12.0, "severity": "HIGH"},
    "low_cash_reserves": {"threshold": 1.0, "points": 8.0, "severity": "MEDIUM"},
    "high_transaction_volatility": {"threshold": 0.45, "points": 8.0, "severity": "LOW"},
    "high_debt_to_assets": {"threshold": 0.8, "points": 10.0, "severity": "MEDIUM"},
    "negative_working_capital": {"threshold": 0.0, "points": 10.0, "severity": "MEDIUM"},
    "high_expense_ratio": {"threshold": 0.95, "points": 8.0, "severity": "MEDIUM"},
}

# --------------------------------------------------------------------------- #
# Cross-document validation (Priority 4)
# --------------------------------------------------------------------------- #
# Deterministic cross-document rules. A finding only contributes to risk AFTER it
# is validated against the extracted numbers — raw model observations never move
# the score. Currency / period conflicts force *manual review* instead of scoring.
CROSS_DOC_REVENUE_DEPOSIT_TOLERANCE = 0.20   # relative mismatch that counts
CROSS_DOC_REVENUE_DEPOSIT_POINTS = 8.0
CROSS_DOC_INVOICE_AR_TOLERANCE = 0.20
CROSS_DOC_INVOICE_AR_POINTS = 6.0
CROSS_DOC_DUPLICATE_INVOICE_POINTS = 10.0

# --------------------------------------------------------------------------- #
# Recommendation / deterministic loan sizing
# --------------------------------------------------------------------------- #
# A conservative multiple of monthly free cash flow, only offered when data is
# adequate and risk is not HIGH. See risk/recommendation.py.
LOAN_MONTHS_OF_FCF = 6.0          # base sizing horizon
LOAN_MIN_DSCR = 1.25              # require headroom above break-even coverage
LOAN_STABILITY_FLOOR = 0.5        # discount factor floor for volatile cash flow

# --------------------------------------------------------------------------- #
# Disclaimer surfaced on every report and in the UI
# --------------------------------------------------------------------------- #
DISCLAIMER = (
    "This prototype provides decision-support information only. It does not "
    "constitute financial, legal, regulatory, or lending advice. Final credit "
    "decisions require qualified human review and appropriate compliance checks."
)

APP_NAME = "FinTrust Gemma"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Explainable SME credit underwriting and financial-document intelligence, "
    "powered by Gemma 4 for extraction and analyst narrative with deterministic "
    "Python for every financial calculation."
)

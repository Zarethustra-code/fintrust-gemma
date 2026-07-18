"""Optional supervised classifier (P(default)) — graceful no-op scaffold.

Mirrors the original project's optional supervised layer. Until a *labeled* SME
default/repayment dataset is available and a model is trained + persisted at
``DEFAULT_MODEL_PATH``, this is a no-op: ``predict_proba`` returns ``None`` and the
scorer treats its contribution as 0. Nothing here is required for the pipeline.

Clearly labelled as optional and inert by default — it never fabricates a
probability.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None  # type: ignore

from financial.feature_extractor import FINANCIAL_FEATURE_ORDER

logger = logging.getLogger("fintrust.supervised")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(_HERE, "data", "supervised_model.joblib")


class SupervisedModel:
    """Thin wrapper around an optional classifier producing P(default) in [0,1]."""

    def __init__(self, booster=None, scaler=None) -> None:
        self.booster = booster
        self.scaler = scaler
        self.feature_order = list(FINANCIAL_FEATURE_ORDER)

    @property
    def is_available(self) -> bool:
        return self.booster is not None

    def predict_proba(self, vector: list[float]) -> Optional[float]:
        if not self.is_available:
            return None
        try:
            x = np.asarray(vector, dtype=float).reshape(1, -1)
            if self.scaler is not None:
                x = self.scaler.transform(x)
            proba = self.booster.predict_proba(x)[0][1]
            return float(max(0.0, min(1.0, proba)))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Supervised predict failed: %s", exc)
            return None

    @classmethod
    def load(cls, path: str = DEFAULT_MODEL_PATH) -> "SupervisedModel":
        if joblib is None or not os.path.exists(path):
            return cls()  # no-op
        try:
            bundle = joblib.load(path)
            return cls(booster=bundle.get("booster"), scaler=bundle.get("scaler"))
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not load supervised model: %s", exc)
            return cls()


_MODEL: Optional[SupervisedModel] = None


def get_supervised_model() -> SupervisedModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = SupervisedModel.load()
    return _MODEL

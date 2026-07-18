"""Isolation Forest anomaly detector for SME financial profiles — the ML component.

Trained on a seed set of *healthy* SME profiles (``data/training_financial_profiles.json``),
so it learns what a financially-normal small business looks like. A profile far
from that manifold gets a high anomaly score. The raw sklearn score is calibrated
onto 0-100 using the training distribution (median-normal -> ~0; at/beyond the 95th
percentile -> ~100).

Documented limits (see README): the model only flags *unusual* profiles; it does
not know good from bad on its own, cannot see data it wasn't given, and never
decides a loan. It is one down-weighted input to a transparent hybrid score.

The fitted (scaler + forest + calibration) bundle is persisted with joblib and
reloaded on later runs; if absent it trains lazily on first use, so the service
works out of the box.

Imputation policy: missing features are filled with the healthy-SME prior (see
``financial.feature_extractor.IMPUTATION_DEFAULTS``) *before* scoring, and the
anomaly contribution is separately down-weighted by data completeness in the
scorer — so a sparse profile can't look anomalous merely for being sparse.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    import joblib
except Exception:  # pragma: no cover - joblib ships with scikit-learn
    joblib = None  # type: ignore

from financial.feature_extractor import FINANCIAL_FEATURE_ORDER, features_from_dict

logger = logging.getLogger("fintrust.anomaly")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(_HERE, "data", "anomaly_model.joblib")
DEFAULT_TRAINING_PATH = os.path.join(_HERE, "data", "training_financial_profiles.json")

# Deterministic seed used everywhere training randomness occurs.
RANDOM_SEED = 42


class AnomalyModel:
    """StandardScaler + IsolationForest with 0-100 calibration."""

    def __init__(
        self,
        scaler: Optional[StandardScaler] = None,
        forest: Optional[IsolationForest] = None,
        calib_lo: float = 0.0,
        calib_hi: float = 1.0,
    ) -> None:
        self.scaler = scaler
        self.forest = forest
        self.calib_lo = calib_lo
        self.calib_hi = calib_hi
        self.feature_order = list(FINANCIAL_FEATURE_ORDER)

    @property
    def is_fitted(self) -> bool:
        return self.scaler is not None and self.forest is not None

    def train(self, vectors: list[list[float]]) -> "AnomalyModel":
        if not vectors:
            raise ValueError("Cannot train AnomalyModel on an empty dataset.")
        matrix = np.asarray(vectors, dtype=float)
        self.scaler = StandardScaler()
        scaled = self.scaler.fit_transform(matrix)
        self.forest = IsolationForest(
            n_estimators=200,
            contamination=0.03,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        self.forest.fit(scaled)

        raw = -self.forest.score_samples(scaled)  # higher => more anomalous
        lo = float(np.percentile(raw, 50))
        hi = float(np.percentile(raw, 95))
        if hi <= lo:  # degenerate spread -> std-based fallback band
            std = float(np.std(raw)) or 1.0
            lo = float(np.median(raw))
            hi = lo + 2.0 * std
        self.calib_lo, self.calib_hi = lo, hi
        return self

    def score(self, vector: list[float]) -> float:
        """Return a normalized 0-100 anomaly score for one feature vector."""
        if not self.is_fitted:
            raise RuntimeError("AnomalyModel is not fitted.")
        x = np.asarray(vector, dtype=float).reshape(1, -1)
        scaled = self.scaler.transform(x)
        raw = float(-self.forest.score_samples(scaled)[0])
        span = self.calib_hi - self.calib_lo
        if span <= 0:
            return 0.0
        normalized = 100.0 * (raw - self.calib_lo) / span
        return float(max(0.0, min(100.0, normalized)))

    def save(self, path: str = DEFAULT_MODEL_PATH) -> None:
        if joblib is None:
            logger.warning("joblib unavailable; skipping model save.")
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "forest": self.forest,
                "calib_lo": self.calib_lo,
                "calib_hi": self.calib_hi,
                "feature_order": self.feature_order,
            },
            path,
        )
        logger.info("Saved anomaly model to %s", path)

    @classmethod
    def load(cls, path: str = DEFAULT_MODEL_PATH) -> Optional["AnomalyModel"]:
        if joblib is None or not os.path.exists(path):
            return None
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # pragma: no cover
            logger.warning("Failed to load anomaly model: %s", exc)
            return None
        if bundle.get("feature_order") != list(FINANCIAL_FEATURE_ORDER):
            logger.info("Persisted model feature order is stale; will retrain.")
            return None
        return cls(
            scaler=bundle["scaler"],
            forest=bundle["forest"],
            calib_lo=bundle["calib_lo"],
            calib_hi=bundle["calib_hi"],
        )

    @classmethod
    def load_or_train(
        cls,
        model_path: str = DEFAULT_MODEL_PATH,
        training_path: str = DEFAULT_TRAINING_PATH,
        persist: bool = True,
    ) -> "AnomalyModel":
        model = cls.load(model_path)
        if model is not None and model.is_fitted:
            logger.info("Loaded anomaly model from %s", model_path)
            return model
        vectors = cls._load_training_vectors(training_path)
        model = cls().train(vectors)
        if persist:
            try:
                model.save(model_path)
            except Exception as exc:  # pragma: no cover
                logger.warning("Could not persist model: %s", exc)
        logger.info("Trained anomaly model on %d seed SME profiles.", len(vectors))
        return model

    @staticmethod
    def _load_training_vectors(training_path: str) -> list[list[float]]:
        with open(training_path, "r", encoding="utf-8") as fh:
            rows = json.load(fh)
        return [features_from_dict(row).vector for row in rows]


_MODEL: Optional[AnomalyModel] = None


def get_anomaly_model() -> AnomalyModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = AnomalyModel.load_or_train()
    return _MODEL


def reset_anomaly_model() -> None:
    """Drop the cached model (tests only)."""
    global _MODEL
    _MODEL = None

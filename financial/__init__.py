"""Deterministic financial engine: normalization, metrics, features, validation."""

from financial.feature_extractor import (
    FINANCIAL_FEATURE_ORDER,
    IMPUTATION_DEFAULTS,
    FeatureSet,
    build_features,
    features_from_dict,
)
from financial.metrics import TOOL_REGISTRY, compute_metrics
from financial.normalizer import CORE_FIELDS, NormalizationResult, normalize
from financial.validators import ConsistencyIssue, ValidationResult, validate_profile

__all__ = [
    "FINANCIAL_FEATURE_ORDER",
    "IMPUTATION_DEFAULTS",
    "FeatureSet",
    "build_features",
    "features_from_dict",
    "TOOL_REGISTRY",
    "compute_metrics",
    "CORE_FIELDS",
    "NormalizationResult",
    "normalize",
    "ConsistencyIssue",
    "ValidationResult",
    "validate_profile",
]

#!/usr/bin/env python3
"""Generate a synthetic training set of *healthy* SME financial profiles.

The Isolation Forest learns "normal" from these, so every row is a plausible,
financially-sound small business. Values are sampled from documented healthy ranges
with a fixed seed, so the dataset (and therefore the model) is fully reproducible.

This is SYNTHETIC, demo-only data — it contains no real businesses. It is a
transparent starter set; swap in a real (still healthy-labelled) dataset for
production and retrain.

Usage:
    python scripts/build_training_set.py               # 200 rows -> data/training_financial_profiles.json
    python scripts/build_training_set.py --count 500 --out data/training_financial_profiles.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from financial.feature_extractor import FINANCIAL_FEATURE_ORDER  # noqa: E402

RANDOM_SEED = 42

# feature -> (mean, std, low, high) describing a healthy SME. The ranges are
# deliberately broad and generous on the "strong" side so a genuinely excellent
# business is treated as normal (not an outlier) by the Isolation Forest — the
# model should react to *unhealthy* shapes, not merely to above-average strength.
_HEALTHY_RANGES: dict[str, tuple[float, float, float, float]] = {
    "revenue_growth": (10.0, 12.0, -20.0, 45.0),
    "gross_margin": (48.0, 14.0, 20.0, 80.0),
    "net_profit_margin": (11.0, 6.0, 0.5, 28.0),
    "operating_margin": (14.0, 6.0, 1.0, 32.0),
    "current_ratio": (2.1, 0.7, 1.05, 4.5),
    "quick_ratio": (1.5, 0.5, 0.8, 3.2),
    "debt_to_equity": (0.85, 0.5, 0.05, 2.0),
    "debt_to_assets": (0.42, 0.15, 0.05, 0.72),
    "debt_service_coverage_ratio": (2.0, 0.7, 1.15, 4.2),
    "cash_flow_coverage": (0.42, 0.22, 0.08, 1.0),
    "receivables_collection_ratio": (0.14, 0.06, 0.02, 0.32),
    "overdue_invoice_ratio": (5.0, 3.5, 0.0, 18.0),
    "expense_ratio": (0.83, 0.07, 0.55, 0.96),
    "cash_reserve_coverage_months": (4.2, 2.0, 1.2, 12.0),
    "transaction_volatility": (0.16, 0.10, 0.02, 0.5),
    "revenue_concentration": (0.12, 0.035, 0.07, 0.28),
    "working_capital_ratio": (0.27, 0.13, 0.03, 0.6),
    "operating_cash_flow_margin": (0.13, 0.06, 0.01, 0.32),
    "avg_invoice_payment_delay_days": (30.0, 12.0, 5.0, 65.0),
}


def generate(count: int, seed: int = RANDOM_SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    # Sanity: ranges cover exactly the feature schema.
    assert set(_HEALTHY_RANGES) == set(FINANCIAL_FEATURE_ORDER), "range/feature mismatch"
    rows: list[dict] = []
    for _ in range(count):
        row: dict[str, float] = {}
        for name in FINANCIAL_FEATURE_ORDER:
            mean, std, low, high = _HEALTHY_RANGES[name]
            value = float(np.clip(rng.normal(mean, std), low, high))
            row[name] = round(value, 4)
        rows.append(row)
    return rows


def main() -> None:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_out = os.path.join(here, "data", "training_financial_profiles.json")
    parser = argparse.ArgumentParser(description="Generate synthetic healthy SME profiles.")
    parser.add_argument("--count", type=int, default=200, help="Number of profiles (default 200).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed (default 42).")
    parser.add_argument("--out", type=str, default=default_out, help="Output JSON path.")
    args = parser.parse_args()

    rows = generate(args.count, args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"Wrote {len(rows)} synthetic healthy SME profiles to {args.out} (seed={args.seed}).")


if __name__ == "__main__":
    main()

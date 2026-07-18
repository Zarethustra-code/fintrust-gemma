"""Reporting-period normalization and currency handling."""

from __future__ import annotations

from financial.currency import distinct_currencies, has_conflict, normalize_currency
from financial.period import normalize_period, periods_conflict


class TestPeriod:
    def test_fiscal_year(self):
        p = normalize_period("FY2025")
        assert p.fiscal_year == 2025 and p.period_type == "annual"
        assert p.period_start == "2025-01-01" and p.period_end == "2025-12-31"

    def test_year_ended(self):
        p = normalize_period("year ended 31 Dec 2025")
        assert p.fiscal_year == 2025 and p.period_end == "2025-12-31"

    def test_quarter(self):
        p = normalize_period("Q4 2025")
        assert p.period_type == "quarter" and p.period_end == "2025-12-31"

    def test_text_date(self):
        p = normalize_period("As at December 31, 2024")
        assert p.fiscal_year == 2024 and p.period_type == "point_in_time"

    def test_bare_year(self):
        assert normalize_period("2023").fiscal_year == 2023

    def test_unknown(self):
        assert normalize_period("whenever").fiscal_year is None
        assert normalize_period(None).period_type == "unknown"

    def test_semantic_equivalence_no_conflict(self):
        a = normalize_period("FY2025")
        b = normalize_period("year ended 31 Dec 2025")
        assert not periods_conflict(a, b)  # same period, different wording

    def test_different_years_conflict(self):
        assert periods_conflict(normalize_period("FY2024"), normalize_period("FY2025"))


class TestCurrency:
    def test_normalize_symbol(self):
        assert normalize_currency("$") == "USD"
        assert normalize_currency("€") == "EUR"
        assert normalize_currency("gbp") == "GBP"

    def test_distinct_and_conflict(self):
        assert distinct_currencies(["USD", "$", None]) == {"USD"}
        assert not has_conflict(["USD", "$"])
        assert has_conflict(["USD", "EUR"])

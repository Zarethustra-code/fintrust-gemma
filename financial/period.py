"""Reporting-period normalization.

Turns the free-text reporting period a document states ("FY2025", "Q4 2025",
"year ended 31 Dec 2025", "as at 31/12/2025", "2025") into a structured
:class:`NormalizedPeriod` with ``fiscal_year``, ``period_type``, ``period_start``
and ``period_end``. Deterministic and dependency-free (stdlib only).

Used to compare periods across documents *semantically* — so "FY2025" and "year
ended 31 Dec 2025" are recognized as the same period rather than a mismatch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_LAST_DAY = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
_QUARTER_END = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}

_YEAR_RE = re.compile(r"(19|20)\d{2}")
_QUARTER_RE = re.compile(r"\bQ([1-4])\b", re.I)
_FY_RE = re.compile(r"\b(?:FY|fiscal year|financial year)\s*'?\s*((?:19|20)\d{2})", re.I)
_DMY_RE = re.compile(r"\b(\d{1,2})[/\-\.](\d{1,2})[/\-\.]((?:19|20)\d{2})\b")
_TEXT_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+((?:19|20)\d{2})\b"           # 31 Dec 2025
    r"|\b([A-Za-z]{3,9})\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b",       # December 31, 2025
    re.I,
)


@dataclass(frozen=True)
class NormalizedPeriod:
    """Structured view of a reporting period. Fields are None when unknown."""

    raw: Optional[str] = None
    fiscal_year: Optional[int] = None
    period_type: str = "unknown"          # annual | quarter | month | point_in_time | unknown
    period_start: Optional[str] = None    # ISO date (YYYY-MM-DD)
    period_end: Optional[str] = None      # ISO date (YYYY-MM-DD)

    def as_dict(self) -> dict:
        return {
            "raw": self.raw,
            "fiscal_year": self.fiscal_year,
            "period_type": self.period_type,
            "period_start": self.period_start,
            "period_end": self.period_end,
        }


def _iso(y: int, m: int, d: int) -> str:
    return f"{y:04d}-{m:02d}-{d:02d}"


def _parse_explicit_date(text: str) -> Optional[tuple[int, int, int]]:
    m = _DMY_RE.search(text)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return y, mo, d
    m = _TEXT_DATE_RE.search(text)
    if m:
        if m.group(1):  # "31 Dec 2025"
            d, mon, y = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        else:            # "December 31, 2025"
            mon, d, y = m.group(4).lower(), int(m.group(5)), int(m.group(6))
        mo = _MONTHS.get(mon[:3]) or _MONTHS.get(mon)
        if mo and 1 <= d <= 31:
            return y, mo, d
    return None


def normalize_period(text: Optional[str]) -> NormalizedPeriod:
    """Best-effort structured parse of a reporting-period string."""
    if not text or not str(text).strip():
        return NormalizedPeriod()
    raw = str(text).strip()
    low = raw.lower()

    # Quarter, e.g. "Q4 2025".
    qm = _QUARTER_RE.search(raw)
    ym = _YEAR_RE.search(raw)
    if qm and ym:
        q = int(qm.group(1))
        year = int(ym.group(0))
        end_m, end_d = _QUARTER_END[q]
        start_m = end_m - 2
        return NormalizedPeriod(
            raw=raw, fiscal_year=year, period_type="quarter",
            period_start=_iso(year, start_m, 1), period_end=_iso(year, end_m, end_d),
        )

    # Explicit "as at / year ended <date>" → point-in-time / annual to that date.
    date = _parse_explicit_date(raw)
    if date:
        y, mo, d = date
        is_point = any(k in low for k in ("as at", "as of", "as on"))
        ptype = "point_in_time" if is_point else "annual"
        start = None if is_point else _iso(y, 1, 1)
        return NormalizedPeriod(
            raw=raw, fiscal_year=y, period_type=ptype,
            period_start=start, period_end=_iso(y, mo, d),
        )

    # Fiscal year "FY2025" / "financial year 2025".
    fym = _FY_RE.search(raw)
    if fym:
        year = int(fym.group(1))
        return NormalizedPeriod(
            raw=raw, fiscal_year=year, period_type="annual",
            period_start=_iso(year, 1, 1), period_end=_iso(year, 12, 31),
        )

    # Bare "Month Year", e.g. "January 2025".
    for token, mo in _MONTHS.items():
        if re.search(rf"\b{token}\b", low) and ym:
            year = int(ym.group(0))
            return NormalizedPeriod(
                raw=raw, fiscal_year=year, period_type="month",
                period_start=_iso(year, mo, 1), period_end=_iso(year, mo, _MONTH_LAST_DAY[mo]),
            )

    # Bare year "2025".
    if ym:
        year = int(ym.group(0))
        return NormalizedPeriod(
            raw=raw, fiscal_year=year, period_type="annual",
            period_start=_iso(year, 1, 1), period_end=_iso(year, 12, 31),
        )

    return NormalizedPeriod(raw=raw)


def periods_conflict(a: NormalizedPeriod, b: NormalizedPeriod) -> bool:
    """True if two periods clearly refer to *different* periods.

    Conservative: unknown/one-sided information is NOT a conflict. A conflict
    requires two known fiscal years that differ, or two known end dates that
    differ materially.
    """
    if a.fiscal_year is not None and b.fiscal_year is not None:
        if a.fiscal_year != b.fiscal_year:
            return True
    if a.period_end and b.period_end and a.fiscal_year == b.fiscal_year:
        # Same year but different end dates and both are annual → conflicting close.
        if a.period_type in ("annual", "point_in_time") and b.period_type in ("annual", "point_in_time"):
            return a.period_end != b.period_end and abs(_year_end_gap(a, b)) > 20
    return False


def _year_end_gap(a: NormalizedPeriod, b: NormalizedPeriod) -> int:
    """Rough day gap between two annual end dates in the same year (month-based)."""
    def month(p: NormalizedPeriod) -> int:
        return int(p.period_end.split("-")[1]) if p.period_end else 0
    return (month(a) - month(b)) * 30

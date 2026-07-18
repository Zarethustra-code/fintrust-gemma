"""Currency handling.

The prototype does **not** ship an FX conversion provider, so values in different
currencies must never be silently compared or merged. This module centralizes that
policy: it normalizes currency tokens, detects conflicts, and reports whether a
conversion is available (currently never — documented honestly). A conflict forces
a *Manual review required* recommendation / lowered confidence upstream, rather
than a bogus mixed-currency ratio.
"""

from __future__ import annotations

from typing import Iterable, Optional

_SYMBOL_TO_ISO = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY", "₩": "KRW", "د.إ": "AED"}
_KNOWN_ISO = {"USD", "EUR", "GBP", "INR", "AUD", "CAD", "SGD", "JPY", "CNY", "AED", "KRW", "CHF", "NZD", "ZAR"}


def normalize_currency(token: Optional[str]) -> Optional[str]:
    """Normalize a currency token to an ISO-ish code (e.g. '$' -> 'USD'). None if unknown."""
    if not token:
        return None
    t = str(token).strip()
    if t in _SYMBOL_TO_ISO:
        return _SYMBOL_TO_ISO[t]
    up = t.upper()
    if up in _KNOWN_ISO:
        return up
    # A leading symbol on an otherwise-empty token.
    for sym, iso in _SYMBOL_TO_ISO.items():
        if t.startswith(sym):
            return iso
    return up[:3] if up.isalpha() and len(up) >= 3 else None


def distinct_currencies(currencies: Iterable[Optional[str]]) -> set[str]:
    """Set of distinct known currencies present (Nones dropped)."""
    out: set[str] = set()
    for c in currencies:
        norm = normalize_currency(c)
        if norm:
            out.add(norm)
    return out


def has_conflict(currencies: Iterable[Optional[str]]) -> bool:
    """True if more than one distinct currency is present."""
    return len(distinct_currencies(currencies)) > 1


def conversion_available(_a: str, _b: str) -> bool:
    """Whether an FX conversion between two currencies is available.

    Always False in this prototype — no FX rate provider is wired in. Kept as an
    explicit seam so a real converter can be added without changing call sites.
    """
    return False

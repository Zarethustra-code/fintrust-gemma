"""Tool registry for the agentic Gemma workflow.

Turns the deterministic financial functions into named, callable **tools** that the
model can *request*. The safety contract is deliberate:

* The model chooses **which** tools to call (by name). It never supplies the raw
  numbers — the arguments are bound from the validated, normalized profile. This is
  the anti-hallucination guarantee: the model can't smuggle a fabricated figure
  into a calculation.
* Every request is validated against the registry (unknown tools are rejected),
  executed only if approved, timed, and logged.

``calculate_credit_score`` is a *meta* tool whose result is the deterministic
hybrid credit-risk score (rules + Isolation Forest); the orchestrator supplies its
result, so it is marked ``meta`` and not auto-executed here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from financial.metrics import (
    calculate_current_ratio,
    calculate_debt_service_coverage_ratio,
    calculate_debt_to_equity,
    calculate_net_profit_margin,
    calculate_quick_ratio,
    calculate_working_capital,
)
from models.financial import FinancialProfile


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arg_fields: tuple[str, ...]                 # profile field names bound as arguments
    fn: Optional[Callable[..., Optional[float]]] = None
    meta: bool = False                          # meta tools are resolved by the orchestrator


@dataclass
class ToolResult:
    name: str
    arguments: dict[str, Optional[float]]
    status: str                                 # executed | rejected_unknown_tool | skipped_missing_data
    result: Optional[float] = None
    execution_ms: float = 0.0
    note: Optional[str] = None


class ToolRegistry:
    """Holds the callable tools and runs them safely against a profile."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._tools)

    def is_registered(self, name: str) -> bool:
        return name in self._tools

    def is_meta(self, name: str) -> bool:
        spec = self._tools.get(name)
        return bool(spec and spec.meta)

    def specs(self) -> list[dict]:
        """Machine-readable specs for the tool-selection prompt."""
        return [
            {"name": s.name, "description": s.description, "arguments": list(s.arg_fields)}
            for s in self._tools.values()
        ]

    def run(self, name: str, profile: FinancialProfile) -> ToolResult:
        """Validate + execute one tool request against the profile (timed)."""
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(name=name, arguments={}, status="rejected_unknown_tool",
                              note="Requested tool is not in the registry.")
        args = {f: profile.get(f) for f in spec.arg_fields}
        if spec.meta or spec.fn is None:
            return ToolResult(name=name, arguments=args, status="skipped_missing_data",
                              note="Meta tool must be resolved by the orchestrator.")
        start = time.perf_counter()
        try:
            result = spec.fn(*[args[f] for f in spec.arg_fields])
        except Exception as exc:  # pragma: no cover - functions are defensive already
            return ToolResult(name=name, arguments=args, status="skipped_missing_data",
                              execution_ms=(time.perf_counter() - start) * 1000.0,
                              note=f"execution error: {exc.__class__.__name__}")
        elapsed = (time.perf_counter() - start) * 1000.0
        if result is None:
            return ToolResult(name=name, arguments=args, status="skipped_missing_data",
                              execution_ms=elapsed, note="Required inputs unavailable.")
        return ToolResult(name=name, arguments=args, status="executed",
                          result=round(float(result), 4), execution_ms=elapsed)


def _build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(ToolSpec(
        "calculate_current_ratio", "Current assets / current liabilities (liquidity).",
        ("current_assets", "current_liabilities"), calculate_current_ratio))
    reg.register(ToolSpec(
        "calculate_quick_ratio", "(Current assets - inventory) / current liabilities.",
        ("current_assets", "inventory", "current_liabilities"), calculate_quick_ratio))
    reg.register(ToolSpec(
        "calculate_dscr", "Debt-service coverage ratio: annual operating cash flow / annual debt service.",
        ("operating_cash_flow", "monthly_debt_payments"), calculate_debt_service_coverage_ratio))
    reg.register(ToolSpec(
        "calculate_debt_to_equity", "Total liabilities / equity (leverage).",
        ("total_liabilities", "equity"), calculate_debt_to_equity))
    reg.register(ToolSpec(
        "calculate_working_capital", "Current assets - current liabilities.",
        ("current_assets", "current_liabilities"), calculate_working_capital))
    reg.register(ToolSpec(
        "calculate_profit_margin", "Net profit / revenue as a percentage.",
        ("net_profit", "revenue"), calculate_net_profit_margin))
    reg.register(ToolSpec(
        "calculate_credit_score",
        "The deterministic hybrid credit-risk score (rules + Isolation Forest), 0-100.",
        (), None, meta=True))
    return reg


# Process-wide registry (stateless tools; safe to share).
REGISTRY = _build_registry()

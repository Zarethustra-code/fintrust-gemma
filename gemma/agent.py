"""Agentic tool-calling loop.

Implements the intended production interaction:

    Gemma requests deterministic financial tools
        -> orchestrator validates each request against the ToolRegistry
        -> Python executes approved tools (bound to validated profile numbers)
        -> results are logged (tool, arguments, result, execution time, status)

The model chooses *which* tools to run; the numbers are always bound from the
validated profile, never supplied by the model. ``calculate_credit_score`` is a
meta tool whose result is the deterministic hybrid score computed elsewhere and
passed in here.
"""

from __future__ import annotations

import time

from financial.tools import REGISTRY
from gemma.client import GemmaBackend
from models.financial import LINE_ITEM_FIELDS, FinancialProfile
from models.response import ToolCall


def available_fields(profile: FinancialProfile) -> list[str]:
    """Canonical fields that have a (observed or derived) value in the profile."""
    return [f for f in LINE_ITEM_FIELDS if profile.get(f) is not None]


def run_tool_calling(
    client: GemmaBackend,
    profile: FinancialProfile,
    credit_risk_score: int,
) -> list[ToolCall]:
    """Ask the model which tools to run, validate + execute them, return the log."""
    specs = REGISTRY.specs()
    requested = client.request_tools(available_fields(profile), specs)

    calls: list[ToolCall] = []
    for name in requested:
        if not REGISTRY.is_registered(name):
            calls.append(ToolCall(
                name=name, arguments={}, status="rejected_unknown_tool",
                requested_by=client.name, note="Requested tool is not registered; rejected.",
            ))
            continue
        if REGISTRY.is_meta(name):  # calculate_credit_score
            start = time.perf_counter()
            score = float(credit_risk_score)
            calls.append(ToolCall(
                name=name, arguments={}, status="executed", result=score,
                execution_ms=round((time.perf_counter() - start) * 1000.0, 3),
                requested_by=client.name,
                note="Deterministic hybrid credit-risk score (rules + Isolation Forest).",
            ))
            continue
        tr = REGISTRY.run(name, profile)
        calls.append(ToolCall(
            name=tr.name, arguments=tr.arguments, status=tr.status, result=tr.result,
            execution_ms=round(tr.execution_ms, 3), requested_by=client.name, note=tr.note,
        ))
    return calls

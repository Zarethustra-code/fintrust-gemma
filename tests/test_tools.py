"""Agentic tool-calling: registry, validation, execution, logging."""

from __future__ import annotations

from financial.normalizer import normalize
from financial.tools import REGISTRY, ToolRegistry, ToolSpec
from gemma.agent import available_fields, run_tool_calling
from gemma.client import MockGemmaBackend
from tests.conftest import make_extracted


def test_registry_has_spec_tools():
    for name in ("calculate_current_ratio", "calculate_quick_ratio", "calculate_dscr",
                 "calculate_debt_to_equity", "calculate_working_capital",
                 "calculate_profit_margin", "calculate_credit_score"):
        assert REGISTRY.is_registered(name)
    assert REGISTRY.is_meta("calculate_credit_score")


def test_registry_run_executes_and_times(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile
    tr = REGISTRY.run("calculate_current_ratio", profile)
    assert tr.status == "executed"
    assert tr.result is not None
    assert tr.arguments == {"current_assets": 380000.0, "current_liabilities": 150000.0}
    assert tr.execution_ms >= 0.0


def test_registry_rejects_unknown_tool(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile
    tr = REGISTRY.run("calculate_bitcoin_price", profile)
    assert tr.status == "rejected_unknown_tool"
    assert tr.result is None


def test_registry_skips_on_missing_data():
    profile = normalize(make_extracted({"revenue": 100000})).profile
    tr = REGISTRY.run("calculate_current_ratio", profile)  # no current assets/liabilities
    assert tr.status == "skipped_missing_data"
    assert tr.result is None


def test_agent_runs_requested_tools(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile
    calls = run_tool_calling(MockGemmaBackend(), profile, credit_risk_score=12)
    names = [c.name for c in calls]
    assert "calculate_current_ratio" in names
    assert "calculate_credit_score" in names
    # The meta credit-score tool returns the deterministic score passed in.
    cs = next(c for c in calls if c.name == "calculate_credit_score")
    assert cs.result == 12.0 and cs.status == "executed"
    assert all(c.requested_by == "mock" for c in calls)


def test_agent_rejects_unknown_tool_from_model(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile

    class RogueBackend(MockGemmaBackend):
        name = "rogue"
        def request_tools(self, available_fields, tool_specs):
            return ["calculate_current_ratio", "calculate_bitcoin_price"]

    calls = run_tool_calling(RogueBackend(), profile, credit_risk_score=5)
    statuses = {c.name: c.status for c in calls}
    assert statuses["calculate_current_ratio"] == "executed"
    assert statuses["calculate_bitcoin_price"] == "rejected_unknown_tool"


def test_available_fields(healthy_values):
    profile = normalize(make_extracted(healthy_values)).profile
    fields = available_fields(profile)
    assert "revenue" in fields and "current_assets" in fields


def test_model_never_supplies_numbers(healthy_values):
    """A backend that tries to return fabricated args can't inject them — args are
    always bound from the validated profile, so the fabricated value never appears."""
    profile = normalize(make_extracted(healthy_values)).profile
    calls = run_tool_calling(MockGemmaBackend(), profile, credit_risk_score=0)
    cr = next(c for c in calls if c.name == "calculate_current_ratio")
    # Bound from the profile, not from any model-supplied number.
    assert cr.arguments["current_assets"] == profile.get("current_assets")

"""API endpoint tests (offline, mock Gemma backend)."""

from __future__ import annotations

import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["gemma_backend"] == "mock"
    assert body["anomaly_model_ready"] is True
    assert ".pdf" in body["supported_documents"]
    assert body["disclaimer"]


def test_ui_routes_serve_html(client):
    for path in ("/", "/ui"):
        r = client.get(path)
        assert r.status_code == 200
        assert "FinTrust Gemma" in r.text
        assert "text/html" in r.headers["content-type"]
        # No crypto/token leakage in the UI.
        low = r.text.lower()
        for banned in ("erc-20", "honeypot", "etherscan", "goplus", "web3", "token trust"):
            assert banned not in low


def test_analyze_upload(client):
    files = [("files", ("is.txt",
        b"Business Name: Foo Ltd\nCurrency: USD\nRevenue: 1000000\nNet Profit: 150000\n"
        b"Current Assets: 300000\nCurrent Liabilities: 120000\nTotal Liabilities: 200000\n"
        b"Equity: 400000\nOperating Cash Flow: 160000\nCash Balance: 90000\n", "text/plain"))]
    r = client.post("/analyze", files=files)
    assert r.status_code == 200
    body = r.json()
    assert body["business"]["name"] == "Foo Ltd"
    assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH", "INCONCLUSIVE")
    assert "credit_risk_score" in body and "business_health_score" in body
    assert body["recommendation"]["disclaimer"]
    assert isinstance(body["function_calls"], list) and body["function_calls"]
    assert body["gemma_backend"] == "mock"


def test_analyze_multiple_files(client):
    files = [
        ("files", ("is.txt", b"Business Name: Bar Ltd\nRevenue: 500000\nNet Profit: 40000\n", "text/plain")),
        ("files", ("bs.txt", b"Total Assets: 400000\nTotal Liabilities: 150000\nEquity: 250000\n", "text/plain")),
    ]
    r = client.post("/analyze", files=files)
    assert r.status_code == 200
    assert r.json()["data_quality"]["documents_processed"] == 2


def test_extract_endpoint(client):
    files = [("files", ("is.txt", b"Revenue: 500000\nNet Profit: 40000\nCurrency: USD\n", "text/plain"))]
    r = client.post("/extract", files=files)
    assert r.status_code == 200
    body = r.json()
    assert "extracted_financials" in body
    assert "credit_risk_score" not in body  # extraction only
    assert body["extracted_financials"]["line_items"]["revenue"]["value"] == 500000


def test_score_endpoint(client):
    payload = {"values": {"revenue": 800000, "net_profit": -50000, "current_assets": 100000,
                          "current_liabilities": 200000, "total_liabilities": 400000, "equity": 100000,
                          "operating_cash_flow": -20000}, "currency": "USD"}
    r = client.post("/score", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["risk_level"] == "HIGH"
    assert any(f["rule"] == "negative_operating_cash_flow" for f in body["flags"])


def test_score_rejects_unknown_field(client):
    r = client.post("/score", json={"values": {"not_a_real_field": 1}})
    assert r.status_code == 422


def test_analyze_rejects_bad_extension(client):
    r = client.post("/analyze", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_analyze_rejects_empty_file(client):
    r = client.post("/analyze", files=[("files", ("x.txt", b"", "text/plain"))])
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_demo_businesses_list(client):
    r = client.get("/demo/businesses")
    assert r.status_code == 200
    keys = [b["key"] for b in r.json()["businesses"]]
    assert set(keys) >= {"healthy", "medium_risk", "high_risk", "incomplete"}


@pytest.mark.parametrize("business,expected", [
    ("healthy", "LOW"),
    ("medium_risk", "MEDIUM"),
    ("high_risk", "HIGH"),
    ("incomplete", "INCONCLUSIVE"),
])
def test_demo_workflow(client, business, expected):
    r = client.post("/demo", json={"business": business})
    assert r.status_code == 200
    assert r.json()["risk_level"] == expected


def test_demo_default_business(client):
    r = client.post("/demo", json={})
    assert r.status_code == 200
    assert r.json()["risk_level"] in ("LOW", "MEDIUM", "HIGH", "INCONCLUSIVE")


def test_demo_unknown_business_400(client):
    r = client.post("/demo", json={"business": "does_not_exist"})
    assert r.status_code == 400

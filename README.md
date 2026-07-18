# FinTrust Gemma

**Explainable SME credit underwriting & financial-document intelligence, powered by Gemma 4.**

Upload a small business's financial documents — invoices, bank statements, balance
sheets, income and cash-flow statements — and FinTrust Gemma reads them with
**Gemma 4**, extracts structured figures, computes every financial ratio with
**deterministic Python**, applies a transparent rule engine and an Isolation-Forest
anomaly check, and produces an **explainable credit-risk report** with a cautious,
human-in-the-loop lending recommendation.

> Built for the **Build with Gemma: Bengaluru AI Sprint** — track: **SME & Financial AI Challenge**.

> ⚠️ **This prototype provides decision-support information only. It does not
> constitute financial, legal, regulatory, or lending advice. Final credit
> decisions require qualified human review and appropriate compliance checks.**

---

## Table of contents

1. [The SME problem](#1-the-sme-problem)
2. [The FinTrust Gemma solution](#2-the-fintrust-gemma-solution)
3. [Why this matters](#3-why-this-matters)
4. [How Gemma 4 is central](#4-how-gemma-4-is-central)
5. [Architecture](#5-architecture)
6. [Native function-calling workflow](#6-native-function-calling-workflow)
7. [Supported documents](#7-supported-documents)
8. [Financial metrics](#8-financial-metrics)
9. [Explainable scoring](#9-explainable-scoring)
10. [Isolation Forest](#10-isolation-forest)
11. [Demo](#11-demo)
12. [Local setup](#12-local-setup)
13. [Configuring the real Gemma model](#13-configuring-the-real-gemma-model)
14. [API documentation](#14-api-documentation)
15. [Docker](#15-docker)
16. [Testing](#16-testing)
17. [Limitations](#17-limitations)
18. [Responsible-AI safeguards](#18-responsible-ai-safeguards)
19. [Hackathon relevance](#19-hackathon-relevance)
20. [Production roadmap](#20-production-roadmap)

---

## 1. The SME problem

Small and medium enterprises are the backbone of most economies, yet they face a
persistent **credit gap**. Underwriting an SME is slow and expensive: a human analyst
must read a pile of inconsistent, semi-structured documents (a PDF income statement
here, a CSV bank export there, a stack of invoices), manually key the numbers into a
spreadsheet, compute ratios, and form a judgement. The result is:

- **Slow decisions** that cost SMEs working capital and growth.
- **Inconsistent, opaque outcomes** that are hard to audit or appeal.
- **High cost-to-serve**, so lenders under-serve exactly the businesses that need credit.

The hard part is that the *inputs* are unstructured and messy, but the *decision*
must be structured, defensible, and explainable.

## 2. The FinTrust Gemma solution

FinTrust Gemma splits the problem along its natural seam:

- **Gemma 4 does the reading** — turning messy documents into structured, evidence-backed financial facts, classifying each document, and flagging cross-document inconsistencies.
- **Deterministic Python does the deciding** — every ratio, rule and score is computed by auditable code, never guessed by a model.
- **Gemma 4 explains the result** — a short analyst narrative grounded *only* in the numbers the deterministic engine produced.

The output is a single structured **FinTrust report** that cleanly separates:
**facts** (extracted, with source & evidence) · **calculations** (deterministic
metrics + a function-call trace) · **rule findings** · **ML anomaly output** ·
**Gemma explanations** · and **what's missing or uncertain**.

## 3. Why this matters

Putting an LLM in the loop is only responsible if it can't invent the numbers a
credit decision rests on. FinTrust Gemma is designed so the model's creativity is
confined to *reading* and *explaining*, while the money-sensitive arithmetic is
deterministic and traceable. That makes the system **faster** than a manual analyst,
**more consistent** than ad-hoc judgement, and — critically — **auditable**: every
point of the score traces back to a feature, a threshold, or a named function call.

## 4. How Gemma 4 is central

Gemma 4 is the reasoning engine, not a bolt-on chatbot. It performs four jobs:

1. **Structured financial extraction** — reads document text and returns validated
   JSON: business identity, currency, reporting period, and each financial line item
   with its **value, currency, period, source document, location, confidence and an
   evidence snippet**. Missing values are returned as `null` — never invented.
2. **Document classification** — labels each file (invoice, bank statement, balance
   sheet, income statement, cash-flow statement, general ledger, tax report, or
   unknown).
3. **Cross-document consistency analysis** — reasons over the *extracted numbers* to
   surface conflicts (revenue vs. deposits, invoices vs. receivables, mismatched
   dates/currencies, duplicates). These are **observations**, not score inputs.
4. **Analyst narrative** — after the deterministic engine runs, Gemma writes a 2–4
   sentence summary grounded **only** in the supplied metrics, flags and data quality.

A **provider abstraction** (`gemma/client.py`) makes the backend swappable:

| Backend | What it is | When to use |
|---|---|---|
| `mock` (default) | Deterministic, offline, no model. Parses the structured demo/test documents by rule and templates the narrative from the computed facts. | Tests, CI, and the zero-setup demo. |
| `local` | A local Hugging Face / Transformers Gemma checkpoint. | Real inference on your own hardware. |
| `api` | An external, OpenAI-compatible Gemma inference endpoint. | Hosted / GPU inference. |

All three implement the same interface, and **every backend's output is validated
against Pydantic schemas before it can touch a report** — Gemma output is treated as
untrusted until it passes.

**Production workflow vs. the mock.** The intended production path is the full
agentic loop in [section 6](#6-native-function-calling-workflow) driven by a **real
Gemma model** (`local` or `api`). The `mock` backend exists **only** for the test
suite, CI, and offline development / the zero-setup demo — it is a deterministic
rule-based stand-in, clearly attributed as `mock` in every report's
`processing.gemma_backend`, and is never presented as a real model result. To run
the real model, set `GEMMA_BACKEND=local` or `api` (see
[section 13](#13-configuring-the-real-gemma-model)); the same agentic tool-calling,
validation, and grounding apply to every backend.

## 5. Architecture

```
              Uploaded Financial Documents  (PDF / CSV / XLSX / PNG / JPG / TXT)
                              │
                              ▼
            ┌───────────────────────────────────┐
            │ document_processing/              │  validate (type/size/empty/filename),
            │  file_validator · pdf/csv/image   │  parse text, scan for prompt injection
            └───────────────────────────────────┘
                              │  text + metadata
                              ▼
            ┌───────────────────────────────────┐
            │ gemma/  (Gemma 4)                 │  extract structured JSON · classify ·
            │  client · prompts · schemas       │  cross-document findings
            │  extractor · narrative            │  ⟶ VALIDATED against Pydantic
            └───────────────────────────────────┘
                              │  ExtractedFinancials (facts + provenance)
                              ▼
            ┌───────────────────────────────────┐
            │ financial/                        │  normalize & validate · derive by
            │  normalizer · metrics · validators│  identity · compute ratios (tools) ·
            │  feature_extractor                │  build scale-free feature vector
            └───────────────────────────────────┘
                   │                       │
                   ▼                       ▼
        ┌────────────────────┐   ┌────────────────────┐
        │ risk/rules.py      │   │ risk/anomaly_model │  Isolation Forest
        │ deterministic rules│   │ (healthy-SME prior)│  (down-weighted by
        └────────────────────┘   └────────────────────┘   data completeness)
                   │                       │
                   └───────────┬───────────┘
                               ▼
                  ┌──────────────────────────┐
                  │ risk/scorer.py           │  credit_risk_score (0–100) +
                  │ hybrid explainable score │  business_health_score (0–100)
                  └──────────────────────────┘
                               │
                               ▼
                  ┌──────────────────────────┐
                  │ risk/recommendation.py   │  cautious decision + deterministic
                  │                          │  loan sizing
                  └──────────────────────────┘
                               │
                               ▼
                  ┌──────────────────────────┐
                  │ gemma/narrative.py       │  Gemma analyst prose,
                  │ (grounded)               │  grounded in the above
                  └──────────────────────────┘
                               │
                               ▼
                   Structured FinTrust Report  ── served to /analyze, /demo, the UI
```

Each layer is a small module with a clean interface; the HTTP layer (`app.py`) and
the orchestration (`service.py`) stay thin.

## 6. Native function-calling workflow

FinTrust runs a **real, agentic tool-calling loop** — not a passive trace:

```
Gemma requests deterministic financial tools (by name)
    → orchestrator validates each request against the ToolRegistry
    → Python executes approved tools (arguments BOUND from the validated profile)
    → results are logged (tool, arguments, result, execution time, status)
    → the validated outputs feed Gemma's final analyst narrative
```

The safety contract is deliberate: **the model chooses *which* tools to call, but
never supplies the numbers.** Each tool's arguments are bound from the validated,
normalized profile — so the model cannot smuggle a fabricated figure into a
calculation. Unknown tool requests are rejected; every call is timed and logged.

The registry (`financial/tools.py:ToolRegistry`) exposes the spec's tools —
`calculate_current_ratio`, `calculate_quick_ratio`, `calculate_dscr`,
`calculate_debt_to_equity`, `calculate_working_capital`, `calculate_profit_margin`,
and the meta `calculate_credit_score` — and the model can request any of them. The
result is the report's **`tool_calls`** list:

```json
{ "name": "calculate_current_ratio",
  "arguments": {"current_assets": 380000, "current_liabilities": 150000},
  "status": "executed", "result": 2.5333, "execution_ms": 0.01, "requested_by": "mock" }
```

Separately, the full deterministic calculation trace (every ratio computed to
populate the report, plus identity-derived composites like
`gross_profit = revenue − COGS`) is kept in **`function_calls`**. Together they make
the "model reasons, code computes" contract fully auditable.

## 7. Supported documents

| Type | Parser | Notes |
|---|---|---|
| PDF | `pypdf` | Text layer only; JavaScript/attachments are never executed. Scanned PDFs need OCR (out of scope). |
| CSV | stdlib `csv` | Delimiter sniffed; rows normalized to `label \| value`. |
| XLSX | `openpyxl` | **Values only, formulas never evaluated** — a spreadsheet can't run code. |
| TXT | stdlib | Plain text. |
| PNG / JPG | optional `pytesseract` | OCR only if the optional stack is installed; otherwise the file is recorded with a clear warning. |

**Multimodal preference order** (for scanned invoices, photographed receipts, bank
statement screenshots, balance-sheet images): the pipeline tries, in order,
(1) **Gemma multimodal** — page/photo images fed directly to a vision-capable Gemma
model (enable with `GEMMA_MULTIMODAL=on` on the `local`/`api` backend; scanned PDFs
are rendered to page images via optional `pdf2image`); (2) **OCR** (optional
`pytesseract`); (3) **plain-text** extraction. OCR is only a fallback.
`processing.multimodal_used` records whether the vision path was taken. *Note: the
multimodal path is fully wired but is exercised only with a real vision model — it
is not tested in this offline repo (no GPU/model), so it is documented as
model-dependent.*

Documents are classified into: `invoice`, `bank_statement`, `balance_sheet`,
`income_statement`, `cash_flow_statement`, `general_ledger`, `tax_report`,
`unknown_financial_document`.

## 8. Financial metrics

FinTrust computes an SME financial profile: revenue & revenue growth; gross,
operating and net margins; current & quick ratios; working capital; debt-to-equity
and debt-to-assets; debt-service coverage; operating cash flow & cash-flow coverage;
receivables collection ratio; overdue-invoice ratio; average invoice payment delay;
expense-to-revenue ratio; cash-reserve coverage (months of runway); transaction
volatility; revenue concentration; plus a data-consistency and document-completeness
view. **Missing data is never treated as risk** — it lowers *confidence* and *data
completeness*, and unavailable features are imputed to a healthy-SME baseline purely
so the anomaly model treats absence neutrally.

## 9. Explainable scoring

Two **independent** scores, both 0–100:

- **Credit-risk score** (0 = lower observed risk, 100 = higher):

  ```
  credit_risk = clamp( rule_penalty_total
                     + W_ANOMALY  · anomaly_score · completeness_factor
                     + W_SUPERVISED · supervised_prob·100   (0 if no model)
                     , 0, 100 )
  ```

  Rule penalties enter at full strength (confirmed, observed conditions); the ML
  anomaly signal is **down-weighted by data completeness** so a sparse profile can't
  look risky merely for being sparse.

- **Business-health score** (0 = weak, 100 = strong): a *separate* weighted average
  of the observed health dimensions (profitability, liquidity, leverage, coverage,
  cash flow, growth). It is **not** `100 − risk`, because the two measure different
  things — a data-poor firm can be low-risk-by-absence yet have an unknown/weak health
  picture, and confirmed red flags penalize risk more sharply than they erode the
  health average.

**Risk levels:** `INCONCLUSIVE` · `LOW` · `MEDIUM` · `HIGH`. The verdict is
**`INCONCLUSIVE`** when too little was observed to decide responsibly *and* no
confirmed rule fired — a low score there reflects missing data, not verified safety.

All thresholds live in one place (`config.py → RULE_THRESHOLDS`). Every fired rule
records its machine name, human message, inspected feature, observed value,
threshold, points and severity. **These are prototype risk indicators, not
regulatory lending rules.**

Three more safeguards make the scores honest about *uncertainty*:

- **Validated cross-document contributions.** Cross-document findings are re-checked
  against the extracted numbers (`risk/cross_document.py`) before they can move the
  score. A confirmed revenue-vs-deposits or invoice-vs-receivables mismatch becomes a
  scored flag; a **currency conflict** or **conflicting reporting period** forces
  *Manual review required* instead (no FX/no single period ⇒ don't compare). Raw
  model observations never change the score directly.
- **Completeness-gated anomaly.** Below `ANOMALY_MIN_COMPLETENESS` (default 0.30) the
  Isolation-Forest contribution is **disabled entirely** (`score_breakdown.anomaly_gated`)
  — too little was observed to trust an "unusualness" judgement.
- **Nullable health.** `business_health_score` is **`null`** (not `50`) when no health
  dimension could be observed, so absence of information is never dressed up as a
  mediocre-but-real score.

## 10. Isolation Forest

The ML component is a scikit-learn **Isolation Forest** trained on a synthetic set of
*healthy* SME profiles (`data/training_financial_profiles.json`), so it learns what
"financially normal" looks like and flags profiles that sit far from that manifold.

- **Training features:** the 19 scale-free ratios/percentages in
  `financial/feature_extractor.py:FINANCIAL_FEATURE_ORDER` (so a corner shop and a
  mid-size firm occupy the same space — the model compares *shape*, not size).
- **Imputation policy:** missing features are filled with a documented healthy-SME
  prior *before* scoring, and the anomaly contribution is separately down-weighted by
  data completeness — a sparse profile can't look anomalous just for being sparse.
- **Calibration:** the raw sklearn score is mapped to 0–100 using the training
  distribution (median-normal → ~0; ≥95th percentile → ~100).
- **Determinism:** fixed random seed (42) for both the synthetic data and the forest.
- **Limitations:** it flags *unusual* profiles, not *bad* ones; it cannot see data it
  wasn't given; and it **never** decides a loan. It is one down-weighted input to a
  transparent hybrid score.

Regenerate a larger training set any time (deterministic):

```bash
python scripts/build_training_set.py --count 500
```

## 11. Demo

Four bundled, fictional, privacy-safe businesses make outcomes easy to demonstrate —
no upload required:

| Business | Profile | Expected outcome |
|---|---|---|
| **Brew & Bloom Cafe** | Profitable, liquid, low leverage | **LOW** risk · *Potentially eligible* (with an indicative amount) |
| **Nordic Timber Works** | Thin margins, tight liquidity, high leverage | **MEDIUM** risk · *Elevated risk / Manual review* |
| **Apex Gadgets Ltd** | Losses, negative cash flow, negative equity, overdue receivables, a cross-document inconsistency | **HIGH** risk · *Not recommended* |
| **TechNova Labs** | A single sparse invoice | **INCONCLUSIVE** · *Insufficient data* |

Run one from the UI's demo selector, or:

```bash
curl -s -X POST localhost:8000/demo -H 'Content-Type: application/json' \
  -d '{"business":"high_risk"}' | python -m json.tool
```

## 12. Local setup

Requires **Python 3.11+**.

```bash
cd fintrust-gemma-main
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt                       # core runtime (offline mock mode)
pip install -r requirements-dev.txt                   # to run the tests

python app.py                                          # starts uvicorn on :8000
# open http://localhost:8000/
```

The app runs **fully offline** with no `.env` (default `GEMMA_BACKEND=mock`). Copy
`.env.example` to `.env` to customize.

## 13. Configuring the real Gemma model

The default `mock` backend is deterministic and offline. To use a **real Gemma 4
model**, pick one of the two model-backed backends via environment variables.

**Local Transformers backend**

```bash
pip install -r requirements-gemma.txt      # transformers + torch (+ accelerate)
# Gemma is gated: accept the license on the model page, then:
huggingface-cli login

export GEMMA_BACKEND=local
export GEMMA_MODEL_ID=google/gemma-2-2b-it   # or gemma-2-9b-it, etc.
python app.py
```

The first request downloads and caches the weights under `~/.cache/huggingface`;
later runs are offline. Decoding is greedy (deterministic). The exact place the real
model is wired in is `gemma/client.py → LocalGemmaBackend._generate`.

**External API backend** (OpenAI-compatible chat endpoint, e.g. vLLM / TGI / a hosted
Gemma route):

```bash
export GEMMA_BACKEND=api
export GEMMA_API_URL=https://your-endpoint/v1/chat/completions
export GEMMA_API_KEY=...            # never hard-code keys; read from the environment
export GEMMA_MODEL_ID=gemma-2-9b-it
python app.py
```

If the model or endpoint is unavailable, backends **degrade gracefully** (extraction
falls back to empty/validated, classification falls back to the deterministic
classifier) — a request never crashes because a model is missing.

## 14. API documentation

Interactive docs at `http://localhost:8000/docs`.

| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness + config (active Gemma backend, model readiness, limits, demo keys). |
| `GET /` · `GET /ui` | The single-page dashboard. |
| `POST /analyze` | **multipart** upload of one or more documents → full FinTrust report. |
| `POST /extract` | **multipart** upload → extraction facts + classification only (no score). |
| `POST /score` | JSON: a pre-built normalized profile → deterministic score & breakdown. |
| `POST /demo` | Analyze a bundled sample business (`{"business": "healthy"}`), no upload. |
| `GET /demo/businesses` | List the bundled demo businesses (drives the UI selector). |

Example — analyze uploads:

```bash
curl -s -X POST localhost:8000/analyze \
  -F "files=@income_statement.pdf" \
  -F "files=@bank_statement.csv" | python -m json.tool
```

Example — score a normalized profile (no documents):

```bash
curl -s -X POST localhost:8000/score -H 'Content-Type: application/json' -d '{
  "values": {"revenue": 800000, "net_profit": -50000, "current_assets": 100000,
             "current_liabilities": 200000, "total_liabilities": 400000,
             "equity": 100000, "operating_cash_flow": -20000},
  "currency": "USD"
}' | python -m json.tool
```

The response shape (abridged):

```json
{
  "analysis_id": "ftg_…",
  "business": { "name": "…", "reporting_period": "…", "currency": "USD" },
  "documents": [ { "filename": "…", "document_type": "income_statement", "warnings": [] } ],
  "extracted_financials": { "line_items": { "revenue": { "value": 1200000, "source_document": "…", "evidence": "…" } } },
  "metrics": { "current_ratio": 2.53, "debt_service_coverage_ratio": 3.06 },
  "business_health_score": 97,
  "credit_risk_score": 0,
  "risk_level": "LOW",
  "recommendation": { "decision": "Potentially eligible", "indicative_financing_capacity": 67000, "capacity_basis": "Indicative capacity = 6 months of free cash flow … — NOT a loan approval.", "suggested_loan_amount": 67000, "currency": "USD", "conditions": ["…"], "disclaimer": "…" },
  "flags": [],
  "score_breakdown": { "rule_penalty_total": 0.0, "anomaly_score": 0.0, "anomaly_gated": false },
  "function_calls": [ { "name": "calculate_current_ratio", "inputs": {"current_assets": 380000, "current_liabilities": 150000}, "output": 2.5333, "status": "ok" } ],
  "tool_calls": [ { "name": "calculate_current_ratio", "arguments": {"current_assets": 380000, "current_liabilities": 150000}, "status": "executed", "result": 2.5333, "execution_ms": 0.01, "requested_by": "mock" } ],
  "cross_document_findings": [],
  "data_quality": { "completeness": 1.0, "confidence": "HIGH", "missing_fields": [], "documents_processed": 4, "warnings": [] },
  "processing": { "gemma_backend": "mock", "gemma_connected": true, "multimodal_used": false, "tool_calls_executed": 7, "extraction_confidence": 0.9, "stage_timings_ms": {"extraction": 1.2, "scoring": 0.6}, "total_ms": 5.5 },
  "explanation": "Credit-risk score 0/100 (LOW; higher = riskier)…",
  "gemma_narrative": "The business presents a LOW credit-risk profile…",
  "gemma_backend": "mock",
  "generated_at": "2026-…Z"
}
```

## 15. Docker

```bash
docker compose up --build          # then open http://localhost:8000/
# or:
docker build -t fintrust-gemma .
docker run -p 8000:8000 fintrust-gemma
```

The image ships with `GEMMA_BACKEND=mock`, so the container is self-contained and
needs no model download or API key. To bake in a local Gemma model:

```bash
docker build --build-arg INSTALL_GEMMA=true -t fintrust-gemma .
docker run -p 8000:8000 -e GEMMA_BACKEND=local \
  -v hf-cache:/home/appuser/.cache/huggingface fintrust-gemma
```

## 16. Testing

The suite is **fully offline and deterministic** — no real Gemma model or paid API
is needed (default backend is `mock`).

```bash
pip install -r requirements-dev.txt
pytest -q
```

Coverage includes: the original project is untouched, file validation
(type/size/empty/filename), **streamed/oversized-upload rejection**, document
classification, extraction schema validation, missing-value handling,
**hallucination prevention** (invented fields dropped, missing values stay `null`),
**malformed-JSON handling**, financial-ratio math, rule thresholds, scoring
boundaries, INCONCLUSIVE classification, **completeness-gated anomaly &
nullable health**, data completeness, the mock Gemma backend, **agentic tool-calling
(registry, validation, rejection of unknown tools, "model never supplies the
numbers")**, **provenance candidates for conflicting values**, **cross-document
validation → risk/manual-review**, **currency & reporting-period normalization**,
**multimodal fallback ordering**, **processing metadata & tool-call trace**, all API
endpoints, the demo workflow and the frontend route. (156 tests, all offline.)

## 17. Limitations

- **Prototype, not a lender.** Thresholds are reasonable defaults for a demo, not
  bank-grade or regulator-approved criteria.
- **Extraction quality depends on the backend.** The `mock` backend parses
  *structured* documents (labelled lines / tables) — it is not an OCR/NLP engine for
  arbitrary real-world PDFs. Use the `local`/`api` backend with a real Gemma model for
  messy inputs.
- **No OCR by default** for scanned images (optional `pytesseract`).
- **Synthetic training data.** The anomaly model learns from generated healthy
  profiles, not a real labelled portfolio.
- **Single-period focus.** Multi-year trend analysis beyond revenue growth is out of
  scope for this prototype.
- **No supervised default model shipped** — the scaffold is present but inert until a
  labelled dataset is provided.

## 18. Responsible-AI safeguards

- **Never invents missing values** — absent fields are `null`; the model is
  instructed not to guess, and unknown/invented field names are dropped at validation.
- **Evidence preserved** — each extracted value keeps its source document and a
  verbatim snippet.
- **Model output is untrusted until validated** — all Gemma JSON is parsed defensively
  and validated with Pydantic; malformed output is safely discarded, not used.
- **Deterministic math** — every financial figure comes from a named Python function,
  recorded in the function-call trace.
- **Uncertainty is explicit** — data completeness, confidence, missing fields and the
  `INCONCLUSIVE` verdict are first-class parts of the report.
- **No regulatory or approval claims** — a prominent disclaimer accompanies every
  report; the recommendation is never a guarantee.
- **No hidden chain-of-thought** — only grounded, final prose is surfaced.
- **Prompt-injection defenses** — document text is fenced and treated as inert data,
  fence tokens are neutralized, and instruction-like content is flagged as a warning.
- **Safe file handling** — MIME/extension/size/empty checks, filename sanitization,
  bounded processing, and **no macro/formula/code execution** from uploads.
- **Minimal logging** — document *contents* are never logged; only filenames, sizes
  and counts.
- **No overwriting conflicting facts** — when documents disagree, every reading is
  kept in `candidates[]` and `selection_reason` explains the choice; nothing is
  silently discarded.
- **The model never supplies the numbers** — in the tool-calling loop the model
  chooses *which* tools to run; arguments are bound from the validated profile, so a
  fabricated figure can't enter a calculation.
- **Currency/period safety** — values in different currencies (no FX) or conflicting
  reporting periods route to *Manual review required* rather than a bogus comparison.
- **Streamed, bounded uploads** — files are read in chunks and rejected the moment
  they exceed the per-file or total-request cap, so an oversized upload can't exhaust
  memory.
- **"Indicative financing capacity", not "loan approval"** — the sized figure is a
  transparent, deterministic capacity with its formula stated; it never implies
  approval.

## 19. Hackathon relevance

FinTrust Gemma targets the **SME & Financial AI Challenge** directly: it takes the
real, unglamorous bottleneck in SME lending — reading messy financial documents — and
uses **Gemma 4 where it is genuinely strong** (turning unstructured documents into
structured, evidence-backed facts and grounded explanations) while keeping every
money-sensitive calculation deterministic and auditable. It is demo-ready out of the
box (no keys, no downloads), yet ships a complete provider abstraction so a real
Gemma checkpoint drops straight in.

## 20. Production roadmap

- Fine-tune / few-shot Gemma for robust extraction from real, unstructured PDFs and
  scans (with OCR); add confidence-calibrated field-level review.
- Train the supervised default model on a real, labelled SME repayment dataset and
  calibrate the blend weights against outcomes.
- Multi-period ingestion and trend analysis; industry-specific benchmarks.
- Human-in-the-loop review queue, audit log, and model/version provenance on every
  decision.
- Bank-grade policy configuration, bias/fairness testing, and the compliance controls
  a real lending decision requires.
- Secure document storage with retention controls and PII handling.

---

*FinTrust Gemma is a hackathon prototype. It is decision-support software, not a
lender, and not a substitute for qualified human underwriting and compliance review.*

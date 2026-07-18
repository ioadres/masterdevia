# Evaluation

TalentScout's evaluation harness (`src/evaluation/`) runs **deterministic checks** and **LLM‑as‑judge metrics** over recorded agent traces. It's built on [DeepEval](https://github.com/confident-ai/deepeval).

> Run all eval commands from `src/` so `.env` and the `evaluation.*` package imports resolve correctly.

## The loop

```bash
# 1. Run the agent over a dataset and record traces
python -m evaluation.runners.run_agent eval_queries

# 2. Generate the deterministic report (report.json → report.html)
python -m evaluation.report

# 3. (Optional, COSTS OpenAI tokens) run the LLM judge
python -m evaluation.judge_run

# 4. Regenerate the report with LLM scores merged in
python -m evaluation.report
```

Outputs land under `src/evaluation/reports/runs/<run_id>/`:

```
runs/<run_id>/
├── traces/                 # recorded agent traces (one JSON per case)
└── results/
    ├── _run_summary.json
    ├── report.json         # source of truth for the run
    ├── report.html         # human-readable report
    └── llm_results.json    # judge scores (after step 3)
```

The cross‑run dashboard is `src/evaluation/reports/index.html`.

## Datasets

Golden datasets live at `src/evaluation/datasets/goldens/`:

- `eval_queries.json` — the full evaluation set
- `smoke.json` — a fast subset for smoke runs

To ingest production traces instead of goldens, use `evaluation.field.parse_trace`.

## Metrics

### Deterministic (no cost, exact)

Defined in `src/evaluation/metrics/deterministic/`:

| Metric | What it checks |
|--------|----------------|
| `OnlyRanksRetrievedCandidates` | Every ranked ID came from the search results — the system never ranks a candidate it didn't retrieve. |
| `RetrievalReachesTaggedCandidates` | The retrieved pool contains candidates carrying the expected skills. |
| `RankingPrioritizesTaggedCandidates` | The final top‑3 includes candidates tagged with the expected skills. |
| `NoForbiddenTermsInOutput` | No forbidden terms leak into generated queries, rerank, final ranking or audit. |

(There is also `RankedCandidatesMatchExpectedSkills`, an auxiliary metric — not part of the canonical exported set or the report loop — that measures how many top‑K candidates cover at least one expected skill.)

### LLM‑as‑judge (non‑deterministic, costs tokens)

Defined in `src/evaluation/metrics/llm/`, judged by `openai/gpt-5-nano` (`src/evaluation/_internal/judge_model.py`, `reasoning_effort="minimal"`):

| Metric | What it assesses |
|--------|------------------|
| `faithfulness_metric` | Justifications are grounded in the candidate's CV (DeepEval `FaithfulnessMetric`). |
| `helpfulness_metric` | Output is useful and actionable for a recruiter (custom GEval). |
| `ranking_quality_metric` | Ranking is coherent with well‑founded justifications (custom GEval). |

> **Read these honestly.** LLM‑as‑judge metrics are non‑deterministic and, unless calibrated against human labels, are a *trend signal* — not ground truth. A high `faithfulness` mostly proves the judging infrastructure works; low custom‑GEval scores on an uncalibrated judge are not proof of poor quality. Prefer the deterministic metrics and error analysis for hard claims.

## Test suites

Run from `src/` (paths below are relative to `src/`):

```bash
# Unit tests — fast, no external calls
pytest evaluation/tests/

# Deterministic evals — no token cost
pytest evaluation/evals/test_deterministic.py
# or: deepeval test run evaluation/evals/test_deterministic.py

# LLM-as-judge evals — COSTS tokens (gated)
RUN_LLM_EVALS=1 deepeval test run evaluation/evals/test_llm_judge.py

# Live end-to-end integration — COSTS tokens + needs live services (gated)
RUN_SUT_INTEGRATION=1 pytest evaluation/tests/test_system_under_test.py

# Robustness evals (cached traces)
pytest evaluation/evals/test_robustness.py
```

The `RUN_LLM_EVALS` and `RUN_SUT_INTEGRATION` gates are **off by default** — set them only when you explicitly want to spend tokens or hit live services.

## Import boundaries (enforced by tests)

`test_package_boundary.py` and `test_evals_boundary.py` pin the canonical paths. Respect them:

- Metrics → `evaluation.metrics.deterministic` (not any legacy path).
- Trace store → `evaluation._internal.trace_store` (not `evaluation.runners`).
- Goldens → `evaluation/datasets/goldens/{eval_queries,smoke}.json`.
- `evaluation.field.schema` exports `FieldTrace`, `FieldCandidate`, `FieldRankingEntry`, `FieldRunMetadata`; `evaluation.field.parse_trace` exports `parse_trace`.

# Evaluation harness — TalentScout AI

DeepEval harness for the candidate–offer matching use case. It runs deterministic metrics and LLM‑as‑judge metrics over recorded agent traces.

> For the conceptual walkthrough and how to read the metrics honestly, see [`docs/evaluation.md`](../../docs/evaluation.md). This README is the harness reference.

## Setup

Install from the project root with the `[evaluation]` extra (the setup scripts already do this):

```bash
pip install -e ".[evaluation,indexing]"
cp src/.env.example src/.env      # fill OPENAI_API_KEY and COHERE_API_KEY
```

Run all commands from `src/` so `.env` and the `evaluation.*` imports resolve.

## Execution flow

```bash
# 1. Run the agent and record traces
python -m evaluation.runners.run_agent eval_queries

# 2. Generate the deterministic report (report.json + report.html)
python -m evaluation.report

# 3. Run the LLM judge (optional, costs OpenAI tokens)
python -m evaluation.judge_run

# 4. Regenerate the report with LLM scores merged in
python -m evaluation.report
```

The HTML report is written to `reports/runs/<run_id>/results/report.html` (alongside `report.json` and `llm_results.json`); traces live in `reports/runs/<run_id>/traces/`. The cross‑run dashboard is `reports/index.html`.

## Datasets

Golden datasets live in `datasets/goldens/`:

- `eval_queries.json` — full evaluation set
- `smoke.json` — fast subset (smoke run)

To ingest production traces, use `evaluation.field.parse_trace`.

## Metrics

### Deterministic (no cost, exact)

| Metric class | Checks |
|---|---|
| `OnlyRanksRetrievedCandidates` | Every ranked ID came from the search results. |
| `RetrievalReachesTaggedCandidates` | The retrieved pool contains candidates with the expected skills. |
| `RankingPrioritizesTaggedCandidates` | The final top‑3 includes candidates tagged with the expected skills. |
| `NoForbiddenTermsInOutput` | No forbidden terms leak into queries, rerank, ranking or audit. |

Also present: `RankedCandidatesMatchExpectedSkills` — an auxiliary metric (not in the canonical exported set or report loop) measuring top‑K coverage of expected skills.

### LLM‑as‑judge (non‑deterministic, costs tokens)

Judged by `openai/gpt-5-nano` (`_internal/judge_model.py`).

| Metric | Assesses |
|---|---|
| `faithfulness_metric` | Justifications grounded in the candidate's CV. |
| `helpfulness_metric` | Useful, actionable output for a recruiter. |
| `ranking_quality_metric` | Coherent ranking with well‑founded justifications. |

> ⚠ LLM metrics are non‑deterministic. Unless calibrated against human labels, treat them as trend signals, not exact facts.

## Structure

```
evaluation/
├── _internal/        # infra helpers (loaders, trace_store, judge_model, test_cases)
├── datasets/goldens/ # golden datasets (eval_queries, smoke)
├── evals/            # DeepEval suites (test_deterministic, test_llm_judge, test_robustness)
├── field/            # production-trace ingestion (schema, parse_trace)
├── metrics/
│   ├── deterministic/  # OnlyRanksRetrieved, RetrievalReachesTagged, RankingPrioritizesTagged, NoForbiddenTerms
│   └── llm/            # faithfulness, helpfulness, ranking_quality
├── reports/          # generated reports (do not commit run outputs)
├── runners/          # run_agent, trace_builder
└── tests/            # unit + boundary tests
```

## Test gates

Run from `src/` (paths relative to `src/`):

```bash
pytest evaluation/tests/                                                   # unit, no external calls
pytest evaluation/evals/test_deterministic.py                             # deterministic, no cost
RUN_LLM_EVALS=1 deepeval test run evaluation/evals/test_llm_judge.py      # LLM judge, costs tokens
RUN_SUT_INTEGRATION=1 pytest evaluation/tests/test_system_under_test.py   # live e2e, costs tokens
```

`RUN_LLM_EVALS` and `RUN_SUT_INTEGRATION` are off by default.

## Environment variables

See `src/.env.example` for the full list. Required: `OPENAI_API_KEY`, `COHERE_API_KEY`.

## Import boundaries

Canonical paths are enforced by `tests/test_package_boundary.py` and `tests/test_evals_boundary.py`:

- Metrics → `evaluation.metrics.deterministic`
- Trace store → `evaluation._internal.trace_store`
- Goldens → `evaluation/datasets/goldens/{eval_queries,smoke}.json`

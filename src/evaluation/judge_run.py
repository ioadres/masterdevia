"""Run the LLM-as-judge metrics ONCE and cache their scores for the report.

This is the only command that spends money. It judges a run's successful traces
with the LLM metrics and writes ``results/llm_results.json``. The report then
reads that cache for free -- you never re-pay to re-read.

    cd proyecto/src
    python -m evaluation.judge_run                 # latest run
    python -m evaluation.judge_run <run_folder>    # a specific run

Metrics are injectable so the orchestration is unit-testable with fakes (no real
judge, no credentials).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.bootstrap import bootstrap

# Load the project .env so the judge has a valid GEMINI_API_KEY. Without this,
# judge_run (which does not import the agent) would fall back to whatever stale
# vars are in the shell and fail with an auth error.
bootstrap()

from evaluation.metrics.llm import (
    faithfulness_metric,
    helpfulness_metric,
    ranking_quality_metric,
)
from evaluation._internal.judge_model import DEFAULT_JUDGE_MODEL
from evaluation._internal.test_cases import trace_to_test_case
from evaluation._internal.trace_store import (
    LLM_RESULTS_FILE,
    latest_run_dir,
    load_successful_traces,
    results_dir,
)


def default_llm_metrics() -> list:
    """The three LLM-judge metrics (each constructs its own default judge)."""
    return [helpfulness_metric(), faithfulness_metric(), ranking_quality_metric()]


def judge_rows(traces: list[dict[str, Any]], metrics: list) -> list[dict[str, Any]]:
    """Measure every LLM metric over every (successful) trace -- PAID per call."""
    rows: list[dict[str, Any]] = []
    for trace in traces:
        test_case = trace_to_test_case(trace)
        results: dict[str, dict[str, Any]] = {}
        for metric in metrics:
            metric.measure(test_case)
            results[metric.__name__] = {
                "score": metric.score,
                "passed": metric.is_successful(),
                "reason": metric.reason,
            }
        rows.append(
            {
                "query_id": trace["meta"]["query_id"],
                "metrics": results,
            }
        )
    return rows


def summarize_llm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-metric pass rates + failures, mirroring the deterministic section."""
    metric_names = list(rows[0]["metrics"]) if rows else []
    per_metric = {}
    for name in metric_names:
        passed = sum(1 for r in rows if r["metrics"][name]["passed"])
        total = len(rows)
        per_metric[name] = {
            "passed": passed,
            "total": total,
            "rate": passed / total if total else 0,
        }
    failures = [
        {
            "query_id": r["query_id"],
            "metric": name,
            "score": r["metrics"][name]["score"],
            "reason": r["metrics"][name]["reason"],
        }
        for r in rows
        for name in metric_names
        if not r["metrics"][name]["passed"]
    ]
    return {"per_metric": per_metric, "failures": failures}


def build_llm_results(
    traces: list[dict[str, Any]], metrics: list, model: str
) -> dict[str, Any]:
    rows = judge_rows(traces, metrics)
    summary = summarize_llm(rows)
    return {
        "judged_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "per_metric": summary["per_metric"],
        "rows": rows,
        "failures": summary["failures"],
    }


def run_llm_judging(
    run_dir: Path | str | None = None,
    *,
    metrics: list | None = None,
    model: str = DEFAULT_JUDGE_MODEL,
) -> Path | None:
    """Judge a run's successful traces and cache results to llm_results.json."""
    run_dir = Path(run_dir) if run_dir else latest_run_dir()
    if run_dir is None:
        print("No hay ejecuciones en reports/runs/. Ejecuta primero la Fase 1.")
        return None

    traces = load_successful_traces(run_dir)
    if not traces:
        print(f"No hay traces exitosos para juzgar en {run_dir}.")
        return None

    metrics = metrics if metrics is not None else default_llm_metrics()
    data = build_llm_results(traces, metrics, model)

    path = results_dir(run_dir) / LLM_RESULTS_FILE
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Juez ejecutado sobre {len(traces)} traces. Caché -> {path}")
    print(
        "Ahora ejecuta 'python -m evaluation.report' "
        "para verlo en el reporte."
    )
    return path


def main() -> None:
    run_dir = sys.argv[1] if len(sys.argv) > 1 else None
    run_llm_judging(run_dir)


if __name__ == "__main__":
    main()

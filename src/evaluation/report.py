"""Results report -- JSON is the source of truth, everything else renders it.

Pipeline:
    traces --> build_report_data() --> report.json  (the source of truth)
                                    --> report.html  (a view of the JSON)
                                    --> console summary

The report NEVER spends money. Deterministic metrics are computed live (free);
LLM-judge scores are read from a cached ``results/llm_results.json`` IF a judge
run produced one (see ``evaluation.judge_run``). When
absent, the ``llm`` section is null ("not judged").

    cd proyecto/src
    python -m evaluation.report                 # latest run
    python -m evaluation.report <run_folder>    # a specific run
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.metrics.deterministic import (
    NoForbiddenTermsInOutput,
    OnlyRanksRetrievedCandidates,
    RankingPrioritizesTaggedCandidates,
    RetrievalReachesTaggedCandidates,
)
from evaluation.metrics.deterministic._base import _is_evaluable
from evaluation._internal.test_cases import trace_to_test_case
from evaluation.report_html import build_html_report, build_index_html
from evaluation._internal.trace_store import (
    LLM_RESULTS_FILE,
    REPORT_JSON_FILE,
    RUNS_DIR,
    latest_run_dir,
    load_traces,
    results_dir,
)

# Deterministic metrics only -- free to run, so the report needs no credentials.
_METRIC_CLASSES = (
    OnlyRanksRetrievedCandidates,
    RetrievalReachesTaggedCandidates,
    RankingPrioritizesTaggedCandidates,
    NoForbiddenTermsInOutput,
)


def evaluate_traces(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run every deterministic metric over every trace; collect score+reason."""
    rows: list[dict[str, Any]] = []
    for trace in traces:
        test_case = trace_to_test_case(trace)
        evaluable = _is_evaluable(trace)
        results: dict[str, dict[str, Any]] = {}
        for metric_cls in _METRIC_CLASSES:
            metric = metric_cls()
            metric.measure(test_case)
            results[type(metric).__name__] = {
                "score": metric.score,
                "passed": metric.is_successful() if metric.score is not None else None,
                "reason": metric.reason,
                "per_skill": getattr(metric, "per_skill", None),
            }
        rows.append(
            {
                "query_id": trace["meta"]["query_id"],
                "error": trace["meta"]["error"],
                "elapsed": trace["meta"]["elapsed_seconds"],
                "evaluable": evaluable,
                "metrics": results,
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-metric pass rates over EVALUABLE traces only."""
    metric_names = list(rows[0]["metrics"]) if rows else []
    evaluable_rows = [r for r in rows if r["evaluable"]]
    per_metric = {}
    for name in metric_names:
        passed = sum(
            1 for r in evaluable_rows
            if r["metrics"][name]["passed"] is True
        )
        total_evaluable = len(evaluable_rows)
        per_metric[name] = {
            "passed": passed,
            "total": total_evaluable,
            "rate": passed / total_evaluable if total_evaluable else 0,
        }
    failures = [
        {
            "query_id": r["query_id"],
            "metric": name,
            "score": r["metrics"][name]["score"],
            "reason": r["metrics"][name]["reason"],
        }
        for r in evaluable_rows
        for name in metric_names
        if r["metrics"][name]["passed"] is False
    ]
    return {"per_metric": per_metric, "failures": failures}


def load_llm_section(run_dir: Path) -> dict[str, Any] | None:
    """Read cached LLM-judge results for this run, or None if never judged."""
    path = results_dir(run_dir) / LLM_RESULTS_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _summarize_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Embed the full per-phase trace for the test-detail view.

    Returns a lightweight summary with all four pipeline phases and no heavy
    CV blobs. Mirrors the new trace shape:
        queries → search (precise/semantic) → rerank → bonus

    Note: ``category`` is intentionally excluded — this package does not segment
    by category.
    """
    meta = trace.get("meta", {})
    return {
        # Golden (what was asked + the expected ground truth).
        "query": meta.get("query", ""),
        "expected_skills": meta.get("expected_skills", []),
        "forbidden_in_output": meta.get("forbidden_in_output", []),
        "max_latency_seconds": meta.get("max_latency_seconds"),
        "notes": meta.get("notes", ""),
        # Phase 1 — generated queries.
        "queries": trace.get("queries", {}),
        # Phase 2 — hybrid search results (cv stripped by trace_builder already).
        "search": trace.get("search", {}),
        # Phase 3 — cross-encoder rerank.
        "rerank": trace.get("rerank", {}),
        # Phase 4 — bonus adjustment + final ranking.
        "bonus": trace.get("bonus", {}),
    }


def build_traces_summary(traces: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map each query_id to its full (CV-stripped) trace, for the detail view."""
    return {t["meta"]["query_id"]: _summarize_trace(t) for t in traces}


def build_report_data(run_dir: Path, traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble the full report.json: deterministic (live) + LLM (cached if any)."""
    rows = evaluate_traces(traces)
    summary = summarize(rows)
    errored = [r["query_id"] for r in rows if r["error"]]
    evaluable_count = sum(1 for r in rows if r["evaluable"])
    not_evaluable_count = len(rows) - evaluable_count
    return {
        "run": run_dir.name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "traces_count": len(rows),
        "errored": errored,
        "run_health": {
            "evaluable": evaluable_count,
            "not_evaluable": not_evaluable_count,
            "total": len(rows),
        },
        "deterministic": {
            "per_metric": summary["per_metric"],
            "rows": rows,
            "failures": summary["failures"],
        },
        "llm": load_llm_section(run_dir),
        "traces": build_traces_summary(traces),
    }


def render_console(data: dict[str, Any]) -> str:
    """A compact console summary of both metric families."""
    lines = [f"Ejecución: {data['run']}  ({data['traces_count']} traces, "
             f"{len(data['errored'])} crashes)"]
    lines.append("Deterministas (gratis):")
    for name, agg in data["deterministic"]["per_metric"].items():
        lines.append(f"  {name:24s} {agg['passed']:>2}/{agg['total']:<2} ({agg['rate']:.0%})")
    if data["llm"]:
        lines.append(f"LLM-juez (modelo {data['llm'].get('model', '?')}):")
        for name, agg in data["llm"]["per_metric"].items():
            lines.append(f"  {name:24s} {agg['passed']:>2}/{agg['total']:<2} ({agg['rate']:.0%})")
    else:
        lines.append(
            "LLM-juez: no ejecutado (ejecuta "
            "'python -m evaluation.judge_run')."
        )
    return "\n".join(lines)


def write_report_json(data: dict[str, Any], run_dir: Path) -> Path:
    path = results_dir(run_dir) / REPORT_JSON_FILE
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def generate_report(run_dir: Path | str | None = None) -> Path | None:
    """Build report.json (+ console summary) for a run (defaults to latest)."""
    run_dir = Path(run_dir) if run_dir else latest_run_dir()
    if run_dir is None:
        print("No hay ejecuciones en reports/runs/. Ejecuta primero la Fase 1.")
        return None

    traces = load_traces(run_dir)
    if not traces:
        print(f"No hay traces en {run_dir}.")
        return None

    data = build_report_data(run_dir, traces)
    json_path = write_report_json(data, run_dir)
    html_path = build_html_report(run_dir)
    index_path = build_index_html()
    print(render_console(data))
    print(f"\nreport.json: {json_path}")
    print(f"report.html: {html_path}")
    print(f"dashboard:   {index_path}")
    return json_path


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg:
        run_dir = Path(arg) if Path(arg).is_absolute() or Path(arg).exists() else RUNS_DIR / arg
    else:
        run_dir = None
    generate_report(run_dir)


if __name__ == "__main__":
    main()

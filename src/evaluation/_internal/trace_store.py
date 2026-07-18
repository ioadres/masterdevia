"""Run-isolated storage with traces and results kept apart.

Every Phase 1 execution writes to its own timestamped run folder under
``reports/runs/<run_id>/``. Inside each run, raw data and reports never mix:

    reports/runs/20260610-143022/
      traces/                 <- raw per-query trace JSONs only
        std_01.json ... adv_04.json
      results/                <- summaries and reports
        _run_summary.json
        report.md
        llm_results.json      (only if the LLM judge was run)
        report_llm.md

Phase 2 (evals + report) reads the LATEST run by default, or any run you point
it at.

Path note: this file lives at
    evaluation/_internal/trace_store.py
so ``Path(__file__).resolve().parent.parent`` resolves to
    evaluation/
and reports land under
    evaluation/reports/runs/
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

# parent      = evaluation/_internal/
# parent.parent = evaluation/
RUNS_DIR = Path(__file__).resolve().parent.parent / "reports" / "runs"
TRACES_SUBDIR = "traces"
RESULTS_SUBDIR = "results"

# Result artifact filenames (shared by the report + html generators).
RUN_SUMMARY_FILE = "_run_summary.json"
REPORT_JSON_FILE = "report.json"
REPORT_HTML_FILE = "report.html"
LLM_RESULTS_FILE = "llm_results.json"
INDEX_FILE = "index.html"


def new_run_dir(run_id: str | None = None) -> Path:
    """Create and return a fresh run folder (defaults to a timestamp id)."""
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def traces_dir(run_dir: Path | str) -> Path:
    """The ``traces/`` subfolder of a run (raw JSONs only), created on demand."""
    path = Path(run_dir) / TRACES_SUBDIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir(run_dir: Path | str) -> Path:
    """The ``results/`` subfolder of a run (summaries + reports), created on demand."""
    path = Path(run_dir) / RESULTS_SUBDIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_runs() -> list[Path]:
    """All run folders, oldest first (timestamp ids sort chronologically)."""
    if not RUNS_DIR.exists():
        return []
    return sorted(p for p in RUNS_DIR.iterdir() if p.is_dir())


def latest_run_dir() -> Path | None:
    """The most recent run folder, or None if no run exists yet."""
    runs = list_runs()
    return runs[-1] if runs else None


def load_traces(run_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load every trace JSON from a run's ``traces/`` folder (default: latest run)."""
    run_dir = Path(run_dir) if run_dir else latest_run_dir()
    if run_dir is None:
        return []
    folder = Path(run_dir) / TRACES_SUBDIR
    if not folder.exists():
        return []
    traces: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")):
        if path.name.startswith("_"):
            continue
        traces.append(json.loads(path.read_text(encoding="utf-8")))
    return traces


def load_successful_traces(
    run_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Traces that completed without error and produced a non-empty ranking."""
    return [
        trace
        for trace in load_traces(run_dir)
        if trace["meta"]["error"] is None
        and len((trace.get("bonus") or {}).get("final_ranking") or []) > 0
    ]

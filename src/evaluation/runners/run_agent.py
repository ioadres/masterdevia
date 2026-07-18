"""Phase 1 driver: run the agent over the golden dataset and persist traces.

Flow:
    load_goldens() --> run_query() (the SUT) --> build_trace() --> reports/traces/*.json

This runner owns the two things the SUT deliberately does NOT: timing each run
and catching crashes (recording them as ``error`` in the trace instead of
blowing up the batch). It writes one trace per golden plus a run-level summary.

The system under test is injected (``sut`` parameter, default ``run_query``), so
tests can drive the whole pipeline with a fake SUT and never touch live
services. Note the summary here is about the RUN (counts, errors, timing) -- it
carries no quality judgement; that is Phase 2's job.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from deepeval.dataset import EvaluationDataset

from evaluation._internal.loaders import DEFAULT_DATASET, load_goldens
from evaluation._internal.trace_store import (
    new_run_dir,
    results_dir,
    traces_dir,
)
from evaluation.runners.trace_builder import build_trace
from evaluation.system_under_test import run_query, DEFAULT_CANDIDATE_IDS

SUT = Callable[[str], Awaitable[tuple[dict[str, Any], str | None]]]


async def run_one(golden, sut: SUT = run_query) -> dict[str, Any]:
    """Run one golden through the SUT, capturing timing and any crash."""
    start = time.perf_counter()
    state: dict[str, Any] = {}
    error: str | None = None
    metadata = golden.additional_metadata or {}
    candidate_ids = metadata.get("candidate_ids", DEFAULT_CANDIDATE_IDS)
    try:
        state, error = await sut(golden.input, candidate_ids)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - start
    return build_trace(golden, state, elapsed_seconds=elapsed, error=error)


def _write_trace(trace: dict[str, Any], output_dir: Path) -> None:
    path = output_dir / f"{trace['meta']['query_id']}.json"
    path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_run_summary(
    traces: list[dict[str, Any]], dataset_name: str = DEFAULT_DATASET
) -> dict[str, Any]:
    errors = [t["meta"]["query_id"] for t in traces if t["meta"]["error"]]
    return {
        "dataset": dataset_name,
        "total_queries": len(traces),
        "errored_queries": errors,
        "error_count": len(errors),
        "total_elapsed_seconds": round(
            sum(t["meta"]["elapsed_seconds"] for t in traces), 2
        ),
    }


def _write_run_summary(
    traces: list[dict[str, Any]], output_dir: Path, dataset_name: str = DEFAULT_DATASET
) -> dict[str, Any]:
    summary = _build_run_summary(traces, dataset_name)
    path = output_dir / "_run_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def run_batch(
    *,
    dataset_name: str = DEFAULT_DATASET,
    run_dir: Path | str | None = None,
    sut: SUT = run_query,
    dataset: EvaluationDataset | None = None,
    rate_limit_delay: float = 0.0,
) -> list[dict[str, Any]]:
    """Run every golden, persist each trace + a run summary, return the traces.

    ``dataset_name`` selects which dataset to load (from ``datasets/goldens/``).
    With no ``run_dir`` a fresh folder named ``<timestamp>-<dataset>`` is created,
    so runs are isolated and you can tell which dataset each one used. Inside the
    run, raw traces go to ``traces/`` and the summary to ``results/``.

    ``rate_limit_delay`` adds a fixed sleep (seconds) between queries — useful
    when the upstream API enforces a calls-per-minute limit (e.g. Cohere trial
    keys: 10 req/min → use rate_limit_delay=7.0).
    """
    dataset = dataset or load_goldens(dataset_name)
    if run_dir is None:
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{dataset_name}"
        run_dir = new_run_dir(run_id)
    else:
        run_dir = Path(run_dir)

    out_traces = traces_dir(run_dir)
    traces: list[dict[str, Any]] = []
    for i, golden in enumerate(dataset.goldens):
        if i > 0 and rate_limit_delay > 0:
            await asyncio.sleep(rate_limit_delay)
        trace = await run_one(golden, sut=sut)
        _write_trace(trace, out_traces)
        traces.append(trace)

    _write_run_summary(traces, results_dir(run_dir), dataset_name)
    return traces


def main() -> None:
    """CLI: ``python -m evaluation.runners.run_agent [dataset_name] [--delay SECONDS]``."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default=DEFAULT_DATASET)
    parser.add_argument("--delay", type=float, default=7.0,
                        help="Seconds to wait between queries (default: 7 — safe for Cohere trial keys)")
    args = parser.parse_args()
    dataset_name = args.dataset
    traces = asyncio.run(run_batch(dataset_name=dataset_name, rate_limit_delay=args.delay))
    summary = _build_run_summary(traces, dataset_name)
    print(
        f"Dataset '{dataset_name}': {summary['total_queries']} consultas, "
        f"{summary['error_count']} con error, "
        f"{summary['total_elapsed_seconds']}s en total."
    )


if __name__ == "__main__":
    main()

"""Load the golden dataset into DeepEval ``Golden`` objects.

Why an explicit mapper (and not ``EvaluationDataset.add_goldens_from_json_file``)
--------------------------------------------------------------------------------
DeepEval's built-in JSON loader maps a flat JSON onto ``Golden`` fields by key
name. Our dataset doesn't line up: the query lives under ``query`` (not
``input``), and every row carries domain metadata (expected_skills, latency
budget, forbidden terms) that has no ``Golden`` field. The explicit mapper below
lets us put the query in ``input`` and tuck everything else into
``additional_metadata``, so no information is lost and downstream metrics can
read the ground truth they need.

A ``Golden`` is a *pending test case*: it holds the input + expectations, never
the ``actual_output`` (that is produced at run time by the system under test).

Note: ``category`` is intentionally excluded. The candidate_offer_matching
package does not slice evals by category — all goldens are treated uniformly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deepeval.dataset import EvaluationDataset, Golden

# Goldens live under <package_root>/datasets/goldens/
GOLDENS_DIR = Path(__file__).resolve().parent.parent / "datasets" / "goldens"
DEFAULT_DATASET = "eval_queries"

# Dataset keys that are NOT the query and NOT category -- everything here
# becomes metadata. category is intentionally excluded.
_METADATA_KEYS = (
    "id",
    "expected_skills",
    "max_latency_seconds",
    "forbidden_in_output",
    "notes",
)


def list_datasets() -> list[str]:
    """Names of the datasets available under ``goldens/`` (without extension)."""
    if not GOLDENS_DIR.exists():
        return []
    return sorted(p.stem for p in GOLDENS_DIR.glob("*.json"))


def resolve_dataset(dataset: str | Path) -> Path:
    """Resolve a dataset name or path to a JSON file.

    Accepts either a bare name (``"eval_queries"`` -> ``goldens/eval_queries.json``)
    or an explicit path to any ``.json`` file. Raises a clear error listing the
    available datasets when the name is unknown.
    """
    candidate = Path(dataset)
    if candidate.suffix == ".json" and candidate.exists():
        return candidate
    path = GOLDENS_DIR / f"{dataset}.json"
    if not path.exists():
        available = ", ".join(list_datasets()) or "(none)"
        raise FileNotFoundError(
            f"Dataset '{dataset}' not found in {GOLDENS_DIR}. "
            f"Available: {available}"
        )
    return path


def _row_to_golden(row: dict[str, Any]) -> Golden:
    """Map one dataset row to a ``Golden``.

    The query goes to ``input`` verbatim (including the empty-string adversarial
    case -- normalization is the SUT's runtime job, not the dataset's). All
    domain fields except category are preserved under ``additional_metadata``.
    """
    metadata = {key: row[key] for key in _METADATA_KEYS if key in row}
    return Golden(input=row["query"], additional_metadata=metadata)


def load_goldens(dataset: str | Path = DEFAULT_DATASET) -> EvaluationDataset:
    """Load a dataset (by name or path) into an ``EvaluationDataset`` of goldens."""
    path = resolve_dataset(dataset)
    rows = json.loads(path.read_text(encoding="utf-8"))
    goldens = [_row_to_golden(row) for row in rows]
    return EvaluationDataset(goldens=goldens)

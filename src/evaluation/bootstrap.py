"""Single source of truth for environment + import-path bootstrap.

Why this exists
---------------
The agent code under ``proyecto/src`` expects two things before it can be
imported:

1. ``src`` and ``src/agents`` on ``sys.path`` (so ``agents.*`` and
   ``evaluation.*`` resolve, and the in-agent ``from settings import ...`` works).
2. The ``.env`` at ``agents/recruiter_agent/.env`` loaded, because
   ``retrieval/settings.py`` instantiates ``Settings()`` at import time and
   ``COHERE_API_KEY`` has no default -- a missing key is a hard crash.

The legacy ``batch_runner.py`` and ``test_llm_judge.py`` each duplicated this
setup. Centralizing it here means every runner, test and metric bootstraps the
exact same way, and the logic is testable and changeable in one place.

Both functions are idempotent and safe to call multiple times.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ``evaluation/bootstrap.py``  -> parents[0] = evaluation/
# ``evaluation/``              -> parents[1] = src/
_SRC_DIR = Path(__file__).resolve().parents[1]
_AGENTS_DIR = _SRC_DIR / "agents"
_ENV_PATH = _SRC_DIR / ".env"

_path_ready = False
_env_loaded = False


def ensure_src_on_path() -> None:
    """Put ``src`` and ``src/agents`` on ``sys.path`` (once)."""
    global _path_ready
    if _path_ready:
        return
    for entry in (str(_SRC_DIR), str(_AGENTS_DIR)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    _path_ready = True


def load_env() -> None:
    """Load the agent ``.env`` so ``Settings()`` can construct at import (once).

    Uses ``override=True`` so the ``.env`` is authoritative: stale ``GEMINI_API_KEY``
    (or other) variables already present in the shell do NOT shadow the project's
    credentials. Without this, an expired token exported in the shell would win
    over the valid keys in the ``.env`` and cause auth failures.
    """
    global _env_loaded
    if _env_loaded:
        return
    from dotenv import load_dotenv

    load_dotenv(_ENV_PATH, override=True)
    _env_loaded = True


def bootstrap() -> None:
    """Run the full bootstrap: path first, then environment."""
    ensure_src_on_path()
    load_env()

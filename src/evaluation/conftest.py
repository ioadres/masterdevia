"""Pytest bootstrap for the candidate_offer_matching evaluation suite.

Ensures ``src`` is importable and the agent ``.env`` is loaded *before* any test
module imports agent or retrieval code. Without this, importing the pipeline
would crash at ``Settings()`` construction (missing ``COHERE_API_KEY``).

This runs once per test session, for every test under
``evaluation/``.
"""

import sys
from pathlib import Path

# Make ``evaluation.bootstrap`` importable regardless
# of pytest's import mode.
# evaluation/conftest.py  -> parent.parent = src/
_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from evaluation.bootstrap import bootstrap

bootstrap()

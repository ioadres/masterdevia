#!/usr/bin/env bash
# =============================================================================
# One-command environment setup for TalentScout AI.
#
# Creates a project-local virtual environment (.venv at the repo root),
# installs runtime + evaluation + indexing dependencies, and bootstraps a
# src/.env from the committed template if one does not exist yet.
#
# Safe to re-run: it skips steps that are already done.
#
# Usage (from anywhere):
#   ./scripts/setup.sh
# =============================================================================
set -euo pipefail

# --- Resolve paths (repo root = parent of this scripts/ directory) -----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
ENV_FILE="$REPO_ROOT/src/.env"
ENV_TMPL="$REPO_ROOT/src/.env.example"

echo "==> TalentScout setup"
echo "    Repo root: $REPO_ROOT"

# --- 1. Pick a Python interpreter -------------------------------------------
if command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON="python"
else
    echo "ERROR: Python 3.11+ not found on PATH. Install it and re-run." >&2
    exit 1
fi

# --- 2. Create the virtualenv (skip if present) -----------------------------
if [ -x "$VENV_PY" ]; then
    echo "==> .venv already exists, reusing it"
else
    echo "==> Creating .venv"
    "$PYTHON" -m venv "$VENV_DIR"
fi

# --- 3. Upgrade pip ----------------------------------------------------------
echo "==> Upgrading pip"
"$VENV_PY" -m pip install --upgrade pip --quiet

# --- 4. Install the project with eval + indexing extras ---------------------
# First attempt: normal install. If a dependency tries to build from source and
# fails (common without prebuilt wheels), retry forcing wheel-only resolution.
echo "==> Installing dependencies (.[evaluation,indexing])"
cd "$REPO_ROOT"
if ! "$VENV_PY" -m pip install -e ".[evaluation,indexing]"; then
    echo "==> Source build failed; retrying wheel-only (--only-binary=:all:)"
    "$VENV_PY" -m pip install --only-binary=:all: -e ".[evaluation,indexing]"
fi

# --- 5. Bootstrap src/.env from the template --------------------------------
if [ -f "$ENV_FILE" ]; then
    echo "==> src/.env already exists, leaving it untouched"
elif [ -f "$ENV_TMPL" ]; then
    cp "$ENV_TMPL" "$ENV_FILE"
    echo "==> Created src/.env from template — FILL IN YOUR KEYS"
else
    echo "==> No src/.env.example found; create src/.env manually"
fi

# --- 6. Done -----------------------------------------------------------------
echo ""
echo "Setup complete."
echo "Next steps:"
echo "  1. Edit src/.env and set OPENAI_API_KEY and COHERE_API_KEY (required)."
echo "  2. Activate the env:   source .venv/bin/activate"
echo "  3. Run a smoke eval:   cd src && python -m evaluation.runners.run_agent smoke --delay 0"

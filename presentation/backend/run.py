"""Launch uvicorn for the presentation backend.

Run from anywhere:
    python presentation/backend/run.py
"""
import os
import subprocess
import sys
from pathlib import Path

# backend/ dir — where main.py lives and uvicorn resolves the module
BACKEND_DIR = Path(__file__).resolve().parent
SRC_DIR     = BACKEND_DIR.parent.parent / "src"
AGENTS_DIR  = SRC_DIR / "agents"

env = os.environ.copy()
python_path_parts = [str(BACKEND_DIR), str(SRC_DIR), str(AGENTS_DIR)]
existing = env.get("PYTHONPATH", "")
env["PYTHONPATH"] = os.pathsep.join(python_path_parts + ([existing] if existing else []))

subprocess.run(
    [sys.executable, "-m", "uvicorn", "main:app", "--reload", "--port", "8000"],
    cwd=str(BACKEND_DIR),
    env=env,
)

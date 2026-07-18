#Requires -Version 5.1
<#
.SYNOPSIS
    One-command environment setup for TalentScout AI.

.DESCRIPTION
    Creates a project-local virtual environment (.venv at the repo root),
    installs the runtime + evaluation + indexing dependencies, and bootstraps
    a src/.env from the committed template if one does not exist yet.

    Safe to re-run: it skips steps that are already done.

.EXAMPLE
    # From anywhere:
    pwsh ./scripts/setup.ps1
#>

$ErrorActionPreference = "Stop"

# --- Resolve paths (repo root = parent of this scripts/ directory) -----------
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir  = Join-Path $RepoRoot ".venv"
$VenvPy   = Join-Path $VenvDir "Scripts\python.exe"
$EnvFile  = Join-Path $RepoRoot "src\.env"
$EnvTmpl  = Join-Path $RepoRoot "src\.env.example"

Write-Host "==> TalentScout setup" -ForegroundColor Cyan
Write-Host "    Repo root: $RepoRoot"

# --- 1. Pick a Python interpreter -------------------------------------------
$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) { $Python = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $Python) {
    Write-Error "Python 3.11+ not found on PATH. Install it and re-run."
}

# --- 2. Create the virtualenv (skip if present) -----------------------------
if (Test-Path $VenvPy) {
    Write-Host "==> .venv already exists, reusing it" -ForegroundColor Yellow
} else {
    Write-Host "==> Creating .venv" -ForegroundColor Cyan
    & $Python.Source -m venv $VenvDir
}

# --- 3. Upgrade pip ----------------------------------------------------------
Write-Host "==> Upgrading pip" -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip --quiet

# --- 4. Install the project with eval + indexing extras ---------------------
# First attempt: normal install. If a dependency tries to build from source and
# fails (common on Windows + newer Python without prebuilt wheels), retry
# forcing wheel-only resolution.
Write-Host "==> Installing dependencies (.[evaluation,indexing])" -ForegroundColor Cyan
Push-Location $RepoRoot
try {
    & $VenvPy -m pip install -e ".[evaluation,indexing]"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "==> Source build failed; retrying wheel-only (--only-binary=:all:)" -ForegroundColor Yellow
        & $VenvPy -m pip install --only-binary=:all: -e ".[evaluation,indexing]"
        if ($LASTEXITCODE -ne 0) { Write-Error "Dependency install failed. See errors above." }
    }
} finally {
    Pop-Location
}

# --- 5. Bootstrap src/.env from the template --------------------------------
if (Test-Path $EnvFile) {
    Write-Host "==> src/.env already exists, leaving it untouched" -ForegroundColor Yellow
} elseif (Test-Path $EnvTmpl) {
    Copy-Item $EnvTmpl $EnvFile
    Write-Host "==> Created src/.env from template — FILL IN YOUR KEYS" -ForegroundColor Green
} else {
    Write-Host "==> No src/.env.example found; create src/.env manually" -ForegroundColor Yellow
}

# --- 6. Done -----------------------------------------------------------------
Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Edit src/.env and set OPENAI_API_KEY and COHERE_API_KEY (required)."
Write-Host "  2. Activate the env:   .\.venv\Scripts\Activate.ps1"
Write-Host "  3. Run a smoke eval:   cd src; python -m evaluation.runners.run_agent smoke --delay 0"

"""Redesigned HTML report for the CandidateOfferMatching eval pipeline.

Design principles (Hamel Husain eval philosophy):
- Immediate PASS / FAIL visibility — no interpretation required
- Plain English everywhere — zero academic jargon (no Recall@K, Precision@K)
- Each metric column answers one yes/no question
- Run Health section separates infrastructure failures from quality evaluation
- Quality metrics computed only over evaluable traces
- Per-phase pipeline diagnosis inside every expandable trace row
- No external CDN — fully self-contained single HTML file

Public API (unchanged from v1):
    build_html_report(run_dir: Path | None = None) -> Path
    build_index_html(runs_base: Path | None = None) -> Path
"""
from __future__ import annotations

import html as _html
import json
import re
from pathlib import Path
from typing import Any

from evaluation._internal.trace_store import (
    INDEX_FILE,
    REPORT_HTML_FILE,
    REPORT_JSON_FILE,
    RUNS_DIR,
    latest_run_dir,
    list_runs,
    load_traces,
    results_dir,
)



# ─── Metric config ────────────────────────────────────────────────────────────
_DET_METRICS: list[tuple[str, str, float]] = [
    ("RetrievalReachesTaggedCandidates",       "¿La búsqueda encontró las skills esperadas?",           1.0),
    ("RankingPrioritizesTaggedCandidates",     "¿El top 3 incluye las skills esperadas?",               1.0),
    ("OnlyRanksRetrievedCandidates",           "¿Solo se rankean candidatos recuperados?",              1.0),
    ("NoForbiddenTermsInOutput",               "¿Sin términos prohibidos en la salida?",                1.0),
]

_LLM_METRICS: list[tuple[str, str, float]] = [
    ("FaithfulnessMetric",   "¿La justificación coincide con los datos del candidato?", 0.7),
    ("HelpfulnessMetric",    "¿Útil para la decisión del reclutador?",                  0.7),
    ("RankingQualityMetric", "¿El orden del ranking tiene sentido?",                     0.7),
]


# ─── CSS (no f-string — no interpolation needed) ─────────────────────────────
_CSS = """
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --green: #16a34a; --green-bg: #dcfce7;
  --red:   #dc2626; --red-bg:   #fee2e2;
  --amber: #d97706; --amber-bg: #fef3c7;
  --blue:  #2563eb; --blue-bg:  #eff6ff;
  --gray:  #6b7280; --gray-bg:  #f3f4f6;
  --bg:     #f8fafc;
  --surface:#ffffff;
  --border: #e2e8f0;
  --text:   #0f172a;
  --muted:  #64748b;
  --mono: ui-monospace, 'SF Mono', 'Cascadia Code', Menlo, monospace;
}
body {
  font-family: system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  background: var(--bg); color: var(--text); font-size: 14px; line-height: 1.55;
}
a { color: var(--blue); text-decoration: none; }
a:hover { text-decoration: underline; }
code { font-family: var(--mono); font-size: 0.9em; }

/* ── Layout ── */
.page { max-width: 1440px; margin: 0 auto; padding: 1.5rem 1.75rem 3rem; }

/* ── Run header ── */
.run-header { margin-bottom: 2rem; padding-bottom: 1.5rem; border-bottom: 1px solid var(--border); }
.run-title { font-size: 1.2rem; font-weight: 700; margin-bottom: 0.3rem; }
.run-title code { background: var(--gray-bg); padding: 0.1em 0.45em; border-radius: 5px; font-size: 0.95em; font-weight: 600; }
.run-date { font-size: 0.82rem; color: var(--muted); margin-bottom: 1.1rem; }
.stat-boxes { display: flex; gap: 1.25rem; flex-wrap: wrap; }
.stat-box { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.25rem; min-width: 260px; }
.stat-box-title { font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 0.6rem; }
.stat-source { font-weight: 400; font-style: italic; text-transform: none; letter-spacing: 0; }
.stat-tally { display: flex; align-items: baseline; gap: 0.45rem; margin-bottom: 0.6rem; }
.tally-pass { font-size: 1.5rem; font-weight: 800; color: var(--green); }
.tally-fail { font-size: 1.5rem; font-weight: 800; color: var(--red); }
.tally-sep  { font-size: 1rem; color: var(--muted); font-weight: 300; }
.tally-total { font-size: 0.82rem; color: var(--muted); align-self: center; }
.stat-note { font-size: 0.75rem; color: var(--muted); margin-top: 0.25rem; }
.msum { display: flex; flex-direction: column; gap: 0; }
.msum-row { display: flex; justify-content: space-between; align-items: center; font-size: 0.79rem; padding: 0.22rem 0; border-top: 1px solid var(--border); gap: 0.5rem; }
.msum-label { color: var(--muted); flex: 1; }
.msum-val { font-weight: 700; font-family: var(--mono); font-size: 0.8rem; white-space: nowrap; }
.msum-ok   .msum-val { color: var(--green); }
.msum-fail .msum-val { color: var(--red); }
.msum-warn .msum-val { color: var(--amber); }

/* ── Section titles ── */
.section-title { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; color: var(--muted); margin-bottom: 1rem; padding-bottom: 0.5rem; border-bottom: 2px solid var(--border); }

/* ── Failure summary ── */
.failure-summary { margin-bottom: 2rem; }
.fm-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 0.75rem; }
.fm-item { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 0.875rem 1rem; }
.fm-item-hdr { display: flex; align-items: center; gap: 0.45rem; margin-bottom: 0.35rem; flex-wrap: wrap; }
.fm-badge { font-size: 0.68rem; font-weight: 800; padding: 0.15rem 0.5rem; border-radius: 10px; white-space: nowrap; }
.fm-item-label { font-size: 0.84rem; font-weight: 600; }
.fm-item-note  { font-size: 0.72rem; color: var(--muted); font-style: italic; }
.fm-item-count { font-size: 0.75rem; color: var(--muted); margin-left: auto; white-space: nowrap; }
.fm-item-desc  { font-size: 0.79rem; color: var(--muted); margin-bottom: 0.45rem; line-height: 1.45; }
.fm-item-traces { display: flex; flex-wrap: wrap; gap: 0.25rem; }
.fm-trace-link { font-size: 0.72rem; font-family: var(--mono); background: var(--gray-bg); color: var(--blue); padding: 0.1rem 0.4rem; border-radius: 4px; }
.fm-trace-link:hover { background: var(--blue-bg); }

/* ── Filters ── */
.trace-section { margin-top: 2rem; }
.filter-bar { display: flex; gap: 0.35rem; flex-wrap: wrap; align-items: center; margin-bottom: 1rem; }
.filter-btn { font-size: 0.78rem; font-weight: 500; padding: 0.28rem 0.7rem; border: 1px solid var(--border); border-radius: 20px; background: var(--surface); color: var(--muted); cursor: pointer; transition: all 0.12s; }
.filter-btn:hover { border-color: var(--blue); color: var(--blue); }
.filter-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); font-weight: 700; }
.filter-sep { font-size: 0.72rem; color: var(--muted); margin: 0 0.2rem; }

/* ── Table ── */
.table-wrap { overflow-x: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; }
th {
  position: sticky; top: 0; z-index: 10;
  background: var(--bg); padding: 0.55rem 0.75rem;
  font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--muted); text-align: left;
  border-bottom: 2px solid var(--border); white-space: nowrap;
}
.th-metric { white-space: normal; max-width: 130px; font-size: 0.65rem; text-align: center; }
td { padding: 0.48rem 0.75rem; border-bottom: 1px solid var(--border); vertical-align: middle; }
tr:last-child > td { border-bottom: none; }
.trace-row { cursor: pointer; transition: background 0.1s; }
.trace-row:hover > td { background: rgba(37,99,235,0.035); }
.trace-row.expanded > td { background: #eff6ff; }
.row-fail > td { background: #fff8f8; }
.row-fail > td:first-child { border-left: 3px solid var(--red); padding-left: calc(0.75rem - 3px); }
.row-pass > td:first-child { border-left: 3px solid var(--green); padding-left: calc(0.75rem - 3px); }
.row-not-evaluable > td { background: var(--gray-bg); opacity: 0.75; }
.row-not-evaluable > td:first-child { border-left: 3px solid var(--gray); padding-left: calc(0.75rem - 3px); }
.detail-row { display: none; }
.detail-row.open { display: table-row; }
.detail-row td { padding: 0; }

/* ── Status badges ── */
.badge { display: inline-block; font-size: 0.69rem; font-weight: 800; padding: 0.2rem 0.55rem; border-radius: 12px; white-space: nowrap; letter-spacing: 0.04em; }
.badge-pass     { background: var(--green-bg); color: var(--green); }
.badge-fail     { background: var(--red-bg);   color: var(--red);   }
.badge-not-run  { background: var(--gray-bg);  color: var(--gray);  border: 1px solid var(--gray); }
.badge-na       { background: var(--gray-bg);  color: var(--muted); font-size: 0.68rem; font-weight: 600; padding: 0.15em 0.45em; border-radius: 4px; }
.badge-ok      { background: var(--green-bg); color: var(--green); }
.badge-suspect { background: var(--amber-bg); color: var(--amber); }
.badge-failed  { background: var(--red-bg);   color: var(--red);   }
.badge-neutral { background: var(--gray-bg);  color: var(--gray);  }
.badge-active  { background: var(--blue-bg);  color: var(--blue);  }

/* ── Table column widths ── */
.td-status { width: 64px; }
.td-id { font-family: var(--mono); font-size: 0.8rem; font-weight: 700; white-space: nowrap; }
.td-offer { max-width: 280px; font-size: 0.83rem; }
.td-fm { white-space: nowrap; }
.td-metric { text-align: center; white-space: nowrap; }
.cell-yes { color: var(--green); font-weight: 700; font-size: 0.82rem; }
.cell-no  { color: var(--red);   font-weight: 700; font-size: 0.82rem; }
.cell-na  { color: var(--muted); font-size: 0.82rem; }
.cell-pass { color: var(--green); font-weight: 800; font-size: 1.1rem; line-height: 1; cursor: default; }
.cell-fail { color: var(--red);   font-weight: 800; font-size: 1.1rem; line-height: 1; cursor: default; }
.phase-highlighted { border-left: 3px solid var(--amber) !important; background: var(--amber-bg) !important; }
.first-failure-box { background: var(--amber-bg); border: 1px solid var(--amber); border-radius: 6px; padding: 0.55rem 0.8rem; margin-bottom: 0.8rem; font-size: 0.83rem; }
.first-failure-label { font-weight: 700; color: var(--amber); margin-right: 0.4rem; }
.fm-pill { display: inline-block; font-size: 0.62rem; font-weight: 800; padding: 0.1rem 0.35rem; border-radius: 8px; margin-right: 0.15rem; cursor: help; }

/* ── Detail content ── */
.detail-content { background: #f1f5f9; padding: 1.25rem 1.5rem 1.5rem; border-top: 2px solid var(--blue); }
.trace-notes { font-size: 0.81rem; background: #fef9c3; border: 1px solid #fde047; border-radius: 6px; padding: 0.5rem 0.8rem; margin-bottom: 1rem; color: #713f12; line-height: 1.5; }
.detail-section-title { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 0.6rem; }

/* ── Phases grid ── */
.phases { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 0.75rem; margin-bottom: 1.25rem; }
.phase { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.phase-hdr { display: flex; align-items: center; justify-content: space-between; padding: 0.48rem 0.875rem; font-size: 0.79rem; font-weight: 600; border-bottom: 1px solid var(--border); }
.phase-ok      > .phase-hdr { border-left: 3px solid var(--green); }
.phase-suspect > .phase-hdr { border-left: 3px solid var(--amber); }
.phase-failed  > .phase-hdr { border-left: 3px solid var(--red);   }
.phase-neutral > .phase-hdr { border-left: 3px solid var(--gray);  }
.phase-na      > .phase-hdr { border-left: 3px solid var(--gray);  }
.phase-body { padding: 0.6rem 0.875rem; font-size: 0.8rem; }
.phase-note { font-size: 0.77rem; color: var(--muted); margin-bottom: 0.2rem; }
.query-row { margin-bottom: 0.3rem; display: flex; flex-direction: column; gap: 0.1rem; }
.query-label { font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.query-val { font-family: var(--mono); font-size: 0.75rem; background: var(--gray-bg); padding: 0.18rem 0.45rem; border-radius: 4px; display: inline-block; word-break: break-word; }
.query-generic { background: #fff7ed; color: #c2410c; }
.skills-row { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.4rem; }
.sk { font-size: 0.71rem; font-weight: 600; padding: 0.15rem 0.45rem; border-radius: 10px; }
.sk-found   { background: var(--green-bg); color: var(--green); }
.sk-missing { background: var(--red-bg);   color: var(--red);   }
.cand-rows { display: flex; flex-direction: column; gap: 0; }
.cand-row { display: flex; gap: 0.45rem; align-items: baseline; font-size: 0.77rem; padding: 0.2rem 0; border-bottom: 1px solid var(--border); }
.cand-row:last-child { border-bottom: none; }
.cand-match    { background: rgba(22,163,74,0.06); }
.cand-no-match { background: rgba(220,38,38,0.04); }
.cand-rank  { font-weight: 700; color: var(--muted); min-width: 26px; font-family: var(--mono); font-size: 0.72rem; }
.cand-id    { font-family: var(--mono); color: var(--blue); font-size: 0.72rem; min-width: 50px; }
.cand-sc    { font-family: var(--mono); color: var(--muted); font-size: 0.7rem; min-width: 44px; }
.cand-sk    { color: var(--text); flex: 1; font-size: 0.75rem; }

/* ── Tech detail (collapsed) ── */
.tech-outer { margin-top: 0.875rem; }
.tech-outer > summary { font-size: 0.75rem; font-weight: 600; color: var(--muted); cursor: pointer; padding: 0.3rem 0; list-style: none; user-select: none; }
.tech-outer > summary::before { content: "▶  "; font-size: 0.55rem; }
details[open] > summary::before { content: "▼  "; }
.tech-inner { margin-top: 0.6rem; display: flex; flex-direction: column; gap: 0.5rem; }
.tech-sec { background: var(--surface); border: 1px solid var(--border); border-radius: 6px; }
.tech-sec > summary { font-size: 0.72rem; font-weight: 600; color: var(--muted); cursor: pointer; padding: 0.38rem 0.75rem; list-style: none; }
.tech-body { padding: 0.5rem 0.75rem 0.65rem; }
.tech-qrow { margin-bottom: 0.35rem; display: flex; flex-direction: column; gap: 0.1rem; }
.tech-label { font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.tech-val { font-family: var(--mono); font-size: 0.73rem; background: var(--gray-bg); padding: 0.18rem 0.45rem; border-radius: 4px; word-break: break-word; white-space: pre-wrap; }
.tech-table { width: 100%; border-collapse: collapse; font-size: 0.77rem; }
.tech-table th { background: var(--bg); font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); padding: 0.3rem 0.5rem; border-bottom: 1px solid var(--border); text-align: left; position: static; }
.tech-table td { padding: 0.28rem 0.5rem; border-bottom: 1px solid var(--border); }
.tech-table tr:last-child td { border-bottom: none; }
.td-cid  { font-family: var(--mono); font-weight: 600; color: var(--blue); }
.td-cloc { color: var(--muted); font-size: 0.72rem; }
.audit-summary { font-size: 0.77rem; color: var(--muted); padding: 0.25rem 0.75rem 0.5rem; }
.audit-sub > summary { font-size: 0.7rem; color: var(--muted); cursor: pointer; padding: 0.2rem 0.75rem; list-style: none; }
.pre-json { font-family: var(--mono); font-size: 0.69rem; background: var(--bg); padding: 0.65rem 0.75rem; border-radius: 4px; white-space: pre-wrap; word-break: break-all; max-height: 200px; overflow-y: auto; margin: 0 0.75rem 0.65rem; }
.table-scroll { overflow-x: auto; }

/* ── LLM judge section ── */
.llm-section { margin-top: 1rem; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.llm-hdr { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); padding: 0.48rem 0.875rem; border-bottom: 1px solid var(--border); background: #faf5ff; display: flex; align-items: center; gap: 0.5rem; }
.llm-warn { font-weight: 400; text-transform: none; letter-spacing: 0; color: #d97706; font-size: 0.72rem; }
.llm-not-run { padding: 0.55rem 0.875rem; font-size: 0.81rem; color: var(--muted); }
.llm-not-run code { background: var(--gray-bg); padding: 0.1em 0.3em; border-radius: 3px; }
.llm-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.llm-table th { background: #faf5ff; font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); padding: 0.32rem 0.75rem; border-bottom: 1px solid var(--border); text-align: left; position: static; }
.llm-table td { padding: 0.38rem 0.75rem; border-bottom: 1px solid var(--border); vertical-align: top; }
.llm-table tr:last-child td { border-bottom: none; }
.llm-reason { font-size: 0.74rem; color: var(--muted); }

/* ── Index page ── */
.idx-table { width: 100%; border-collapse: collapse; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
.idx-table th { background: var(--bg); font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); padding: 0.5rem 0.75rem; border-bottom: 2px solid var(--border); text-align: left; }
.idx-table td { padding: 0.45rem 0.75rem; border-bottom: 1px solid var(--border); font-size: 0.85rem; }
.idx-table tr:last-child td { border-bottom: none; }

@media (max-width: 768px) {
  .page { padding: 1rem; }
  .stat-boxes { flex-direction: column; }
  .phases { grid-template-columns: 1fr; }
}
"""

# ─── JS (no f-string) ─────────────────────────────────────────────────────────
_JS = """
function toggleDetail(id) {
  var row = document.getElementById('dr-' + id);
  if (!row) return;
  var isOpen = row.classList.contains('open');
  document.querySelectorAll('.detail-row.open').forEach(function(r) { r.classList.remove('open'); });
  document.querySelectorAll('.trace-row.expanded').forEach(function(r) { r.classList.remove('expanded'); });
  if (!isOpen) {
    row.classList.add('open');
    var tr = document.getElementById('tr-' + id);
    if (tr) tr.classList.add('expanded');
  }
}

function filterBy(filter) {
  document.querySelectorAll('.filter-btn').forEach(function(b) { b.classList.remove('active'); });
  var btn = document.querySelector('[data-filter="' + filter + '"]');
  if (btn) btn.classList.add('active');

  document.querySelectorAll('.detail-row.open').forEach(function(r) { r.classList.remove('open'); });
  document.querySelectorAll('.trace-row.expanded').forEach(function(r) { r.classList.remove('expanded'); });

  document.querySelectorAll('.trace-row').forEach(function(row) {
    var id = row.dataset.id;
    var dr = document.getElementById('dr-' + id);
    var show = false;
    if (filter === 'all') {
      show = true;
    } else if (filter === 'failed') {
      show = row.dataset.pass === '0' && row.dataset.evaluable !== '0';
    } else if (filter === 'not-evaluable') {
      show = row.dataset.evaluable === '0';
    } else {
      show = false;
    }
    row.style.display = show ? '' : 'none';
    if (dr) { dr.style.display = 'none'; }
  });
}
"""


# ─── Utility helpers ──────────────────────────────────────────────────────────

def _e(s: Any) -> str:
    """HTML-escape any value."""
    return _html.escape(str(s)) if s is not None else ""


def _extract_ratio(reason: str) -> str:
    """Extract 'X/Y' from '2/3 expected skills covered...'"""
    m = re.match(r"(\d+/\d+)", reason or "")
    return m.group(1) if m else ""


# ─── Diagnosis helpers ────────────────────────────────────────────────────────

_GENERIC_PATTERNS = {
    "", "candidate", "candidates",
    "professional candidate for recruitment",
    "professional candidate",
    "recruitment candidate", "recruitment",
}


def _is_generic_query(q: str) -> bool:
    if not q:
        return True
    s = q.strip().lower()
    if s in _GENERIC_PATTERNS:
        return True
    words = s.split()
    return len(words) <= 2 and "candidate" in words


def _query_phase_status(queries: dict) -> str:
    pq = (queries.get("precise_query") or "").strip()
    sq = (queries.get("semantic_query") or "").strip()
    active = [q for q in [pq, sq] if q]
    if not active:
        return "FAILED"
    n_generic = sum(1 for q in active if _is_generic_query(q))
    if n_generic == len(active):
        return "FAILED"
    if n_generic > 0:
        return "SUSPECT"
    return "OK"


def _candidate_has_tagged_skill(c: dict, skill: str) -> bool:
    """Check if candidate has skill explicitly tagged in their `skills` array.

    Uses exact case-insensitive match only — same logic as RetrievalReachesTaggedCandidates
    and RankingPrioritizesTaggedCandidates metrics. Does NOT check cv text, to avoid
    false positives from free-text mentions (e.g. "I want to learn Kubernetes").
    """
    return skill.lower() in {s.lower() for s in (c.get("skills") or [])}


def _skills_coverage(
    candidates: list[dict], expected: list[str]
) -> tuple[list[str], list[str]]:
    found, missing = [], []
    for sk in expected:
        if any(_candidate_has_tagged_skill(c, sk) for c in candidates):
            found.append(sk)
        else:
            missing.append(sk)
    return found, missing


def _search_phase_status(pool: list[dict], expected: list[str]) -> str:
    if not expected:
        return "N/A"
    found, _ = _skills_coverage(pool, expected)
    ratio = len(found) / len(expected)
    if ratio >= 1.0:
        return "OK"
    if ratio >= 0.5:
        return "SUSPECT"
    return "FAILED"


def _rerank_phase_status(score: float | None, expected: list[str]) -> str:
    if not expected or score is None:
        return "N/A"
    if score >= 0.8:
        return "OK"
    if score >= 0.5:
        return "SUSPECT"
    return "FAILED"


# ─── HTML building blocks ─────────────────────────────────────────────────────

def _phase_badge(status: str) -> str:
    cls_map = {
        "OK":      "badge-ok",
        "SUSPECT": "badge-suspect",
        "FAILED":  "badge-failed",
        "NEUTRAL": "badge-neutral",
        "ACTIVE":  "badge-active",
        "N/A":     "badge-neutral",
    }
    label = {"SUSPECT": "DUDOSO", "FAILED": "FALLÓ", "NEUTRAL": "—",
             "N/A": "N/A", "ACTIVE": "ACTIVO"}.get(status, status)
    return f'<span class="badge {cls_map.get(status, "badge-neutral")}">{_e(label)}</span>'


def _overall_badge(passed: bool) -> str:
    if passed:
        return '<span class="badge badge-pass">PASA</span>'
    return '<span class="badge badge-fail">FALLA</span>'


def _binary_cell(passed: bool | None, reason: str = "") -> str:
    """Binary table cell: ✓ / ✗ / N/A badge. No scores in the table.

    Scores and per_skill breakdowns belong in the drilldown detail, not the row.
    Reason is shown on hover via the title attribute.
    """
    if passed is None:
        return '<span class="badge badge-na">N/A</span>'
    title = f' title="{_e(reason)}"' if reason else ""
    if passed:
        return f'<span class="cell-pass"{title}>✓</span>'
    return f'<span class="cell-fail"{title}>✗</span>'


# Pipeline stage order for first-failure identification.
# Upstream stages first — the first one that fails is the root cause.
_FIRST_FAILURE_STAGES = [
    (
        "RetrievalReachesTaggedCandidates",
        "search",
        "La búsqueda no encontró las skills esperadas. "
        "Revisar la generación de consultas y los resultados de search.precise/semantic.",
    ),
    (
        "RankingPrioritizesTaggedCandidates",
        "ranking",
        "El reordenador no priorizó las skills esperadas. "
        "Los candidatos etiquetados se recuperaron pero no llegaron al top 3. Revisar rerank.candidates vs bonus.final_ranking.",
    ),
    (
        "OnlyRanksRetrievedCandidates",
        "bonus",
        "El ranking contiene candidatos no recuperados. "
        "Revisar bonus.final_ranking — IDs que no están en el pool de búsqueda.",
    ),
    (
        "NoForbiddenTermsInOutput",
        "policy",
        "Término prohibido en la salida. "
        "Revisar las consultas y los campos nombre/skills del candidato.",
    ),
]


def _first_failure(
    metrics: dict, expected_skills: list[str]
) -> tuple[str, str] | None:
    """Return (stage_key, hypothesis) for the first failing metric, or None.

    Skips skill-coverage metrics when expected_skills is empty (metric is N/A).
    Returns None when all metrics pass or trace is not evaluable.
    """
    skill_metrics = {
        "RetrievalReachesTaggedCandidates",
        "RankingPrioritizesTaggedCandidates",
    }
    for metric_key, stage, hypothesis in _FIRST_FAILURE_STAGES:
        if metric_key in skill_metrics and not expected_skills:
            continue
        m = metrics.get(metric_key) or {}
        if m.get("passed") is False:
            return stage, hypothesis
    return None


def _yn_cell(passed: bool | None, reason: str = "", score: float | None = None) -> str:
    if passed is None:
        return '<span class="cell-na">—</span>'
    if passed:
        ratio = _extract_ratio(reason)
        suffix = f" ({ratio})" if ratio else ""
        return f'<span class="cell-yes">✓ Sí{_e(suffix)}</span>'
    ratio = _extract_ratio(reason)
    if ratio:
        suffix = f" ({ratio})"
    elif score is not None:
        suffix = f" ({score * 100:.0f}%)"
    else:
        suffix = ""
    return f'<span class="cell-no">✗ No{_e(suffix)}</span>'


def _skill_pills(skills: list[str], cls: str, prefix: str = "") -> str:
    return "".join(
        f'<span class="sk {cls}">{_e(prefix)}{_e(s)}</span>' for s in skills
    )


# ─── Per-trace detail builder ─────────────────────────────────────────────────

def _build_phase_queries(queries: dict, status: str, extra_cls: str = "") -> str:
    pq = (queries.get("precise_query") or "").strip()
    sq = (queries.get("semantic_query") or "").strip()
    bq = (queries.get("bonus_query") or "").strip()

    rows = ""
    for label, val in [("Precise", pq), ("Semantic", sq), ("Bonus", bq)]:
        if not val:
            continue
        disp = (val[:130] + "…") if len(val) > 130 else val
        gcls = " query-generic" if _is_generic_query(val) else ""
        rows += (
            f'<div class="query-row">'
            f'<span class="query-label">{label}</span>'
            f'<code class="query-val{gcls}">{_e(disp)}</code>'
            f'</div>'
        )
    if not rows:
        rows = '<p class="phase-note" style="color:var(--red)">No se generaron consultas.</p>'

    phase_cls = f"phase-{status.lower()}{extra_cls}"
    return (
        f'<div class="phase {phase_cls}">'
        f'<div class="phase-hdr"><span>Fase 1 — Generación de consultas</span>'
        f'{_phase_badge(status)}</div>'
        f'<div class="phase-body">{rows}</div>'
        f'</div>'
    )


def _build_phase_search(
    search: dict, expected: list[str], status: str, extra_cls: str = ""
) -> str:
    n_precise = len((search.get("precise") or {}).get("candidates", []))
    n_semantic = len((search.get("semantic") or {}).get("candidates", []))
    total = search.get("total_retrieved", n_precise + n_semantic)

    body = f'<p class="phase-note">{total} recuperados ({n_precise} precisa · {n_semantic} semántica)</p>'

    if expected:
        precise_cands = (search.get("precise") or {}).get("candidates", [])
        semantic_cands = (search.get("semantic") or {}).get("candidates", [])
        pool: dict[Any, dict] = {}
        for c in precise_cands + semantic_cands:
            if c.get("id") is not None and c["id"] not in pool:
                pool[c["id"]] = c
        found, missing = _skills_coverage(list(pool.values()), expected)
        pills = _skill_pills(found, "sk-found", "✓ ") + _skill_pills(missing, "sk-missing", "✗ ")
        body += f'<div class="skills-row">{pills}</div>'
    else:
        body += '<p class="phase-note">Sin skills esperadas definidas.</p>'

    phase_cls = f"phase-{status.lower()}{extra_cls}"
    return (
        f'<div class="phase {phase_cls}">'
        f'<div class="phase-hdr"><span>Fase 2 — Búsqueda</span>'
        f'{_phase_badge(status)}</div>'
        f'<div class="phase-body">{body}</div>'
        f'</div>'
    )


def _build_phase_rerank(
    rerank: dict, expected: list[str], status: str, extra_cls: str = ""
) -> str:
    cands = (rerank.get("candidates") or [])
    expected_lower = {s.lower() for s in expected}

    rows_html = ""
    for i, c in enumerate(cands):
        is_match = bool(any(_candidate_has_tagged_skill(c, sk) for sk in expected_lower)) if expected else None
        match_cls = ""
        if is_match is True:
            match_cls = " cand-match"
        elif is_match is False:
            match_cls = " cand-no-match"
        c_skills = c.get("skills") or []
        skills_str = ", ".join(c_skills[:5]) + ("…" if len(c_skills) > 5 else "")
        sc = c.get("score")
        sc_str = f"{sc:.3f}" if isinstance(sc, (int, float)) else "—"
        rows_html += (
            f'<div class="cand-row{match_cls}">'
            f'<span class="cand-rank">#{i+1}</span>'
            f'<span class="cand-id">{_e(c.get("id", "?"))}</span>'
            f'<span class="cand-sc">{sc_str}</span>'
            f'<span class="cand-sk">{_e(skills_str)}</span>'
            f'</div>'
        )
    n_total = len(cands)
    if not rows_html:
        rows_html = '<p class="phase-note">Sin candidatos en la salida del reordenamiento.</p>'

    phase_cls = f"phase-{status.lower()}{extra_cls}"
    return (
        f'<div class="phase {phase_cls}">'
        f'<div class="phase-hdr"><span>Fase 3 — Reordenamiento</span>'
        f'{_phase_badge(status)}</div>'
        f'<div class="phase-body"><div class="cand-rows">{rows_html}</div></div>'
        f'</div>'
    )


def _build_phase_bonus(trace_queries: dict, bonus: dict, status: str, extra_cls: str = "") -> str:
    bq = (trace_queries.get("bonus_query") or "").strip()
    audit = bonus.get("audit") or {}
    reordered = audit.get("candidates_reordered", 0) or 0
    zones = audit.get("zones_formed", "?")

    if bq:
        body = f'<p class="phase-note">Consulta bonus: <code>{_e(bq)}</code></p>'
        body += f'<p class="phase-note">Zonas: {_e(zones)} · Reordenados: {_e(reordered)}</p>'
        entries = audit.get("entries") or []
        moved = [e for e in entries if e.get("rank_before") != e.get("rank_after")]
        if moved:
            body += '<div class="cand-rows" style="margin-top:0.4rem">'
            for e in moved:
                cid = e.get("candidate_id", "?")
                rb = e.get("rank_before", "?")
                ra = e.get("rank_after", "?")
                delta = (rb - ra) if isinstance(rb, int) and isinstance(ra, int) else 0
                arrow = f"↑{delta}" if delta > 0 else f"↓{abs(delta)}"
                color = "var(--green)" if delta > 0 else "var(--red)"
                body += (
                    f'<div class="cand-row" style="gap:0.5rem">'
                    f'<span class="cand-id">#{cid}</span>'
                    f'<span class="cand-rank" style="color:var(--muted)">#{rb}→#{ra}</span>'
                    f'<span style="font-weight:600;color:{color}">{arrow}</span>'
                    f'</div>'
                )
            body += '</div>'
    else:
        body = '<p class="phase-note">Sin consulta bonus — ranking sin cambios.</p>'

    phase_cls = f"phase-{status.lower()}{extra_cls}"
    return (
        f'<div class="phase {phase_cls}">'
        f'<div class="phase-hdr"><span>Fase 4 — Ajuste bonus</span>'
        f'{_phase_badge(status)}</div>'
        f'<div class="phase-body">{body}</div>'
        f'</div>'
    )


def _build_tech_section(trace: dict) -> str:
    queries = trace.get("queries") or {}
    search  = trace.get("search")  or {}
    bonus   = trace.get("bonus")   or {}

    # Full queries
    q_rows = ""
    for label, key in [("Precise", "precise_query"), ("Semantic", "semantic_query"), ("Bonus", "bonus_query")]:
        val = (queries.get(key) or "").strip()
        if val:
            q_rows += (
                f'<div class="tech-qrow">'
                f'<span class="tech-label">{label}</span>'
                f'<code class="tech-val">{_e(val)}</code>'
                f'</div>'
            )
    queries_sec = (
        f'<details class="tech-sec">'
        f'<summary>Consultas completas</summary>'
        f'<div class="tech-body">{q_rows or "<em>Ninguna</em>"}</div>'
        f'</details>'
    )

    # Search pool
    precise_cands  = (search.get("precise")  or {}).get("candidates", [])
    semantic_cands = (search.get("semantic") or {}).get("candidates", [])
    seen: set = set()
    pool_rows = ""
    for c in precise_cands + semantic_cands:
        cid = c.get("id")
        if cid in seen:
            continue
        seen.add(cid)
        sk = ", ".join((c.get("skills") or [])[:5])
        pool_rows += (
            f'<tr>'
            f'<td class="td-cid">{_e(cid)}</td>'
            f'<td>{_e(sk)}</td>'
            f'<td class="td-cloc">{_e(c.get("location", ""))}</td>'
            f'</tr>'
        )
    pool_sec = (
        f'<details class="tech-sec">'
        f'<summary>Pool de búsqueda ({len(seen)} candidatos)</summary>'
        f'<div class="tech-body table-scroll">'
        f'<table class="tech-table">'
        f'<thead><tr><th>ID</th><th>Skills (top 5)</th><th>Ubicación</th></tr></thead>'
        f'<tbody>{pool_rows}</tbody>'
        f'</table></div></details>'
    )

    # Bonus audit
    audit = bonus.get("audit") or {}
    audit_sec = ""
    if audit:
        bq   = _e(audit.get("bonus_query", "—"))
        zo   = _e(audit.get("zones_formed", "?"))
        reor = _e(audit.get("candidates_reordered", 0))
        raw  = _e(json.dumps(audit, indent=2, ensure_ascii=False))
        audit_sec = (
            f'<details class="tech-sec">'
            f'<summary>Auditoría bonus</summary>'
            f'<p class="audit-summary">Consulta bonus: {bq} · Zonas: {zo} · Reordenados: {reor}</p>'
            f'<details class="audit-sub">'
            f'<summary>JSON crudo</summary>'
            f'<pre class="pre-json">{raw}</pre>'
            f'</details></details>'
        )

    return (
        f'<details class="tech-outer">'
        f'<summary>Detalle técnico</summary>'
        f'<div class="tech-inner">{queries_sec}{pool_sec}{audit_sec}</div>'
        f'</details>'
    )


def _build_llm_section(llm_scores: dict | None) -> str:
    if not llm_scores:
        return (
            '<div class="llm-section">'
            '<div class="llm-hdr">Juez LLM</div>'
            '<div class="llm-not-run">Aún no ejecutado — '
            'usar <code>python -m evaluation.judge_run</code></div>'
            '</div>'
        )
    rows = ""
    for key, label, thr in _LLM_METRICS:
        entry = llm_scores.get(key)
        if entry is None:
            rows += f'<tr><td>{_e(label)}</td><td class="cell-na">—</td><td class="cell-na llm-reason">no ejecutado</td></tr>'
            continue
        score  = entry.get("score")
        passed = entry.get("passed", False)
        reason = (entry.get("reason") or "")[:200]
        if score is None:
            sc_html = '<span class="cell-na">—</span>'
        else:
            pct = f"{score * 100:.0f}%"
            cls = "cell-yes" if passed else "cell-no"
            icon = "✓" if passed else "✗"
            sc_html = f'<span class="{cls}">{icon} {pct}</span>'
        rows += (
            f'<tr><td>{_e(label)}</td><td>{sc_html}</td>'
            f'<td class="llm-reason">{_e(reason)}</td></tr>'
        )
    return (
        '<div class="llm-section">'
        '<div class="llm-hdr">Juez LLM '
        '<span class="llm-warn">(no determinista — tomar como señal, no como verdad absoluta)</span></div>'
        f'<table class="llm-table">'
        '<thead><tr><th>Pregunta</th><th>Score</th><th>Razón</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
    )


def _build_detail(
    tid: str,
    trace: dict,
    metrics: dict,
    llm_scores: dict | None,
    first_fail_stage: str | None = None,
) -> str:
    expected = trace.get("expected_skills") or []
    notes    = (trace.get("notes") or "").strip()
    queries  = trace.get("queries") or {}
    search   = trace.get("search")  or {}
    rerank   = trace.get("rerank")  or {}
    bonus    = trace.get("bonus")   or {}

    # Phase statuses — used for phase badges in drilldown
    qs = _query_phase_status(queries)
    precise_cands  = (search.get("precise")  or {}).get("candidates", [])
    semantic_cands = (search.get("semantic") or {}).get("candidates", [])
    pool_dict: dict[Any, dict] = {}
    for c in precise_cands + semantic_cands:
        if c.get("id") is not None and c["id"] not in pool_dict:
            pool_dict[c["id"]] = c
    ss = _search_phase_status(list(pool_dict.values()), expected)

    # Use RankingPrioritizesTaggedCandidates score for rerank status
    rank_m     = metrics.get("RankingPrioritizesTaggedCandidates") or {}
    rank_score = rank_m.get("score")
    rs         = _rerank_phase_status(rank_score, expected)

    bq        = (queries.get("bonus_query") or "").strip()
    audit     = bonus.get("audit") or {}
    reordered = audit.get("candidates_reordered", 0) or 0
    bs = "ACTIVE" if reordered > 0 else ("OK" if bq else "NEUTRAL")

    # First-failure box
    first_fail_html = ""
    if first_fail_stage:
        _STAGE_LABELS = {
            "search":  "La búsqueda no encontró las skills esperadas",
            "ranking": "El reordenador no priorizó las skills esperadas",
            "bonus":   "El ranking contiene candidatos no recuperados",
            "policy":  "Término prohibido en la salida",
        }
        for _, stage, hypothesis in _FIRST_FAILURE_STAGES:
            if stage == first_fail_stage:
                label = _STAGE_LABELS.get(stage, stage)
                first_fail_html = (
                    f'<div class="first-failure-box">'
                    f'<span class="first-failure-label">Primer fallo → {_e(label)}</span>'
                    f'{_e(hypothesis)}'
                    f'</div>'
                )
                break

    # Metric scores detail (per_skill breakdowns) — Hamel: scores in the drilldown
    scores_rows = ""
    for key, label in [
        ("RetrievalReachesTaggedCandidates",   "¿La búsqueda encontró las skills esperadas?"),
        ("RankingPrioritizesTaggedCandidates", "¿El top 3 incluye las skills esperadas?"),
    ]:
        m = metrics.get(key) or {}
        per_skill = m.get("per_skill") or {}
        score     = m.get("score")
        if per_skill:
            pills = "".join(
                f'<span class="badge" style="background:{"var(--green-bg)" if v else "var(--red-bg)"};'
                f'color:{"var(--green)" if v else "var(--red)"};margin:0 0.2rem 0.2rem 0">'
                f'{"✓" if v else "✗"} {_e(sk)}</span>'
                for sk, v in per_skill.items()
            )
            pct = f"{score * 100:.0f}%" if score is not None else "—"
            scores_rows += (
                f'<div style="margin-bottom:0.4rem">'
                f'<span style="font-size:0.78rem;color:var(--muted);margin-right:0.4rem">{_e(label)} ({pct}):</span>'
                f'{pills}</div>'
            )
    scores_html = ""
    if scores_rows:
        scores_html = (
            f'<div class="detail-section-title">Detalle de cobertura de skills</div>'
            f'<div style="margin-bottom:1rem">{scores_rows}</div>'
        )

    # Notes block
    notes_html = ""
    if notes:
        notes_html = f'<div class="trace-notes"><strong>Nota:</strong> {_e(notes)}</div>'

    # Phase cards — highlighted phase gets amber border if it matches first_fail_stage
    def _phase_extra_cls(stage_key: str) -> str:
        return " phase-highlighted" if stage_key == first_fail_stage else ""

    phases_html = (
        '<div class="detail-section-title">Diagnóstico del pipeline</div>'
        '<div class="phases">'
        + _build_phase_queries(queries, qs, extra_cls=_phase_extra_cls("queries"))
        + _build_phase_search(search, expected, ss, extra_cls=_phase_extra_cls("search"))
        + _build_phase_rerank(rerank, expected, rs, extra_cls=_phase_extra_cls("ranking"))
        + _build_phase_bonus(queries, bonus, bs, extra_cls=_phase_extra_cls("bonus"))
        + '</div>'
    )

    tech_html = _build_tech_section(trace)
    llm_html  = _build_llm_section(llm_scores)

    return (
        f'<div class="detail-content">'
        f'{notes_html}{first_fail_html}{scores_html}{phases_html}{tech_html}{llm_html}'
        f'</div>'
    )


# ─── Table row builder ────────────────────────────────────────────────────────

def _build_row(row: dict, trace: dict | None, llm_scores: dict | None) -> str:
    tid       = row["query_id"]
    metrics   = row.get("metrics") or {}
    evaluable = row.get("evaluable", True)

    trace      = trace or {}
    expected   = trace.get("expected_skills") or []
    forbidden  = trace.get("forbidden_in_output") or []
    query_text = trace.get("query") or ""

    offer_short = (query_text[:80] + "…") if len(query_text) > 80 else query_text

    # ── NOT EVALUABLE: distinct visual state, all cells N/A ──────────────────
    if not evaluable:
        na_cell = '<td class="td-metric"><span class="badge badge-na">N/A</span></td>'
        metric_cells = na_cell * 4
        status_html = '<span class="badge badge-not-run">NO EJEC.</span>'
        detail_html = _build_detail(tid, trace, metrics, llm_scores, first_fail_stage=None)
        return (
            f'<tr id="tr-{_e(tid)}" class="trace-row row-not-evaluable" '
            f'data-id="{_e(tid)}" data-pass="0" data-evaluable="0" '
            f'onclick="toggleDetail(\'{_e(tid)}\')">\n'
            f'  <td class="td-status">{status_html}</td>\n'
            f'  <td class="td-id"><a id="{_e(tid)}">{_e(tid)}</a></td>\n'
            f'  <td class="td-offer" title="{_e(query_text)}">{_e(offer_short)}</td>\n'
            f'  {metric_cells}\n'
            f'</tr>\n'
            f'<tr id="dr-{_e(tid)}" class="detail-row">\n'
            f'  <td colspan="6">{detail_html}</td>\n'
            f'</tr>\n'
        )

    # ── EVALUABLE: binary cells, first-failure detection ─────────────────────
    all_pass    = all(v.get("passed") is True for v in metrics.values()
                      if v.get("passed") is not None)
    any_fail    = any(v.get("passed") is False for v in metrics.values())
    row_cls     = "row-pass" if (not any_fail) else "row-fail"
    status_html = _overall_badge(not any_fail)

    first_fail  = _first_failure(metrics, expected)
    first_fail_stage = first_fail[0] if first_fail else None

    def _metric_td(key: str) -> str:
        # Skill metrics are N/A when no expected_skills defined
        if key in ("RetrievalReachesTaggedCandidates", "RankingPrioritizesTaggedCandidates") and not expected:
            return '<td class="td-metric"><span class="badge badge-na">N/A</span></td>'
        # Forbidden metric is N/A when no forbidden terms defined
        if key == "NoForbiddenTermsInOutput" and not forbidden:
            return '<td class="td-metric"><span class="badge badge-na">N/A</span></td>'
        m      = metrics.get(key) or {}
        passed = m.get("passed")
        reason = m.get("reason") or ""
        return f'<td class="td-metric">{_binary_cell(passed, reason)}</td>'

    metric_cells = (
        _metric_td("RetrievalReachesTaggedCandidates")
        + _metric_td("RankingPrioritizesTaggedCandidates")
        + _metric_td("OnlyRanksRetrievedCandidates")
        + _metric_td("NoForbiddenTermsInOutput")
    )

    detail_html = _build_detail(tid, trace, metrics, llm_scores, first_fail_stage=first_fail_stage)

    return (
        f'<tr id="tr-{_e(tid)}" class="trace-row {row_cls}" '
        f'data-id="{_e(tid)}" data-pass="{"0" if any_fail else "1"}" data-evaluable="1" '
        f'onclick="toggleDetail(\'{_e(tid)}\')">\n'
        f'  <td class="td-status">{status_html}</td>\n'
        f'  <td class="td-id"><a id="{_e(tid)}">{_e(tid)}</a></td>\n'
        f'  <td class="td-offer" title="{_e(query_text)}">{_e(offer_short)}</td>\n'
        f'  {metric_cells}\n'
        f'</tr>\n'
        f'<tr id="dr-{_e(tid)}" class="detail-row">\n'
        f'  <td colspan="6">{detail_html}</td>\n'
        f'</tr>\n'
    )


# ─── Header ───────────────────────────────────────────────────────────────────

def _build_header(report: dict) -> str:
    run    = report.get("run", "—")
    gen_at = (report.get("generated_at") or "")[:19].replace("T", " ")
    total  = report.get("traces_count", 0)

    run_health     = report.get("run_health") or {}
    evaluable      = run_health.get("evaluable", total)
    not_evaluable  = run_health.get("not_evaluable", 0)

    det      = report.get("deterministic") or {}
    det_rows = [r for r in (det.get("rows") or []) if r.get("evaluable")]
    n_pass   = sum(
        1 for r in det_rows
        if all(v.get("passed") is True for v in (r.get("metrics") or {}).values())
    )
    n_fail   = evaluable - n_pass

    per_metric = det.get("per_metric") or {}
    msum_rows  = ""
    for key, label, thr in _DET_METRICS:
        m     = per_metric.get(key) or {}
        psd   = m.get("passed", 0)
        tot_m = m.get("total", evaluable)
        rate  = m.get("rate", 0)
        cls   = "msum-ok" if rate >= 1.0 else ("msum-fail" if rate < thr else "msum-warn")
        msum_rows += (
            f'<div class="msum-row {cls}">'
            f'<span class="msum-label">{_e(label)}</span>'
            f'<span class="msum-val">{psd}/{tot_m}</span>'
            f'</div>'
        )

    # Run Health box
    health_cls = "stat-box-warn" if not_evaluable > 0 else ""
    health_note = ""
    if not_evaluable > 0:
        pct = int(not_evaluable / total * 100) if total else 0
        health_note = (
            f'<p class="stat-note" style="color:var(--red)">'
            f'⚠ {not_evaluable} traza{"s" if not_evaluable != 1 else ""} no se ejecutaron '
            f'({pct}%). Las métricas de calidad cubren solo las trazas evaluables.</p>'
        )

    health_box = (
        f'<div class="stat-box {health_cls}">'
        '<div class="stat-box-title">Estado del run</div>'
        f'<div class="stat-tally">'
        f'<span class="tally-pass">{evaluable} Evaluables</span>'
        f'<span class="tally-sep">/</span>'
        f'<span class="tally-total">{total} Total</span>'
        f'</div>'
        f'{health_note}'
        f'</div>'
    )

    auto_box = (
        '<div class="stat-box">'
        '<div class="stat-box-title">Calidad — chequeos deterministas '
        '<span class="stat-source">(solo trazas evaluables)</span></div>'
        f'<div class="stat-tally">'
        f'<span class="tally-pass">{n_pass} Pasan</span>'
        f'<span class="tally-sep">/</span>'
        f'<span class="tally-fail">{n_fail} Fallan</span>'
        f'<span class="tally-total">de {evaluable}</span>'
        f'</div>'
        f'<div class="msum">{msum_rows}</div>'
        f'</div>'
    )

    return (
        '<header class="run-header">'
        '<div class="run-meta">'
        f'<h1 class="run-title">Evaluación: <code>{_e(run)}</code></h1>'
        f'<span class="run-date">{_e(gen_at)} · {total} trazas</span>'
        '</div>'
        f'<div class="stat-boxes">{health_box}{auto_box}</div>'
        '</header>'
    )


# ─── Failure summary ─────────────────────────────────────────────────────────

def _build_failure_summary(report: dict) -> str:
    """Group failed evaluable traces by first failure stage.

    Hamel principle: show the FIRST failure per trace (upstream errors cause
    downstream failures). Groups give the reviewer a prioritized list of what
    to investigate, not a flat list of all failing metric combinations.
    """
    det  = report.get("deterministic") or {}
    rows = det.get("rows") or []

    # Separate not-evaluable from quality failures
    not_evaluable = [r for r in rows if not r.get("evaluable")]
    failed_eval   = [r for r in rows if r.get("evaluable") and
                     any(v.get("passed") is False for v in (r.get("metrics") or {}).values())]

    if not failed_eval and not not_evaluable:
        return (
            '<section class="failure-summary">'
            '<h2 class="section-title">Fallos de este run</h2>'
            '<p style="color:var(--green);margin-top:0.5rem">Sin fallos en las trazas evaluables. ✓</p>'
            '</section>'
        )

    # Group failed evaluable traces by first-failure stage
    from collections import defaultdict
    groups: dict[str, list] = defaultdict(list)
    ungrouped: list = []

    for r in failed_eval:
        metrics  = r.get("metrics") or {}
        trace_id = r["query_id"]
        # Recover expected_skills from report traces section if available
        trace_data = (report.get("traces") or {}).get(trace_id) or {}
        expected   = trace_data.get("expected_skills") or []
        ff = _first_failure(metrics, expected)
        if ff:
            stage, _ = ff
            groups[stage].append((trace_id, ff[1]))
        else:
            ungrouped.append(trace_id)

    # Stage display labels and hypotheses
    _STAGE_META = {
        "search":  ("La búsqueda no encontró las skills esperadas",      "Revisar la generación de consultas y los resultados de search.precise/semantic."),
        "ranking": ("El reordenador no priorizó las skills esperadas", "Los candidatos etiquetados se recuperaron pero no llegaron al top 3. Revisar rerank.candidates vs bonus.final_ranking."),
        "bonus":   ("El ranking contiene candidatos no recuperados",  "Revisar bonus.final_ranking — IDs que no están en el pool de búsqueda."),
        "policy":  ("Término prohibido en la salida",                   "Revisar las consultas y los campos nombre/skills del candidato."),
    }

    items = ""
    for stage_key, stage_traces in groups.items():
        label, hypothesis = _STAGE_META.get(stage_key, (stage_key, "Investigar la métrica que falló."))
        n = len(stage_traces)
        links = " ".join(
            f'<a class="fm-trace-link" href="#{qid}">{_e(qid)}</a>'
            for qid, _ in stage_traces
        )
        items += (
            f'<div class="fm-item">'
            f'<div class="fm-item-hdr">'
            f'<span class="fm-item-label">{_e(label)}</span>'
            f'<span class="fm-item-count">{n} traza{"s" if n != 1 else ""}</span>'
            f'</div>'
            f'<p class="fm-item-desc">→ {_e(hypothesis)}</p>'
            f'<div class="fm-item-traces">{links}</div>'
            f'</div>'
        )

    if ungrouped:
        links = " ".join(f'<a class="fm-trace-link" href="#{qid}">{_e(qid)}</a>' for qid in ungrouped)
        items += (
            f'<div class="fm-item">'
            f'<div class="fm-item-hdr">'
            f'<span class="fm-item-label">Otros fallos</span>'
            f'<span class="fm-item-count">{len(ungrouped)}</span>'
            f'</div>'
            f'<div class="fm-item-traces">{links}</div>'
            f'</div>'
        )

    # Not-evaluable group
    if not_evaluable:
        n = len(not_evaluable)
        links = " ".join(
            f'<a class="fm-trace-link" href="#{r["query_id"]}">{_e(r["query_id"])}</a>'
            for r in not_evaluable
        )
        items = (
            f'<div class="fm-item">'
            f'<div class="fm-item-hdr">'
            f'<span class="badge badge-not-run" style="margin-right:0.4rem">NO EJEC.</span>'
            f'<span class="fm-item-label">No se ejecutaron</span>'
            f'<span class="fm-item-count">{n} traza{"s" if n != 1 else ""}</span>'
            f'</div>'
            f'<p class="fm-item-desc">→ El pipeline crasheó o devolvió salida vacía. Resolver problemas de infra/rate-limit antes de re-evaluar la calidad.</p>'
            f'<div class="fm-item-traces">{links}</div>'
            f'</div>'
        ) + items

    return (
        '<section class="failure-summary">'
        '<h2 class="section-title">Fallos de este run — por etapa del primer fallo</h2>'
        f'<div class="fm-grid">{items}</div>'
        '</section>'
    )


# ─── Filter bar ──────────────────────────────────────────────────────────────

def _build_filters(report: dict) -> str:
    rows          = (report.get("deterministic") or {}).get("rows") or []
    total         = len(rows)
    evaluable     = [r for r in rows if r.get("evaluable")]
    not_eval      = total - len(evaluable)
    n_fail        = sum(
        1 for r in evaluable
        if any(v.get("passed") is False for v in (r.get("metrics") or {}).values())
    )
    return (
        '<div class="filter-bar">'
        f'<button class="filter-btn active" onclick="filterBy(\'all\')" data-filter="all">Todos ({total})</button>'
        f'<button class="filter-btn" onclick="filterBy(\'failed\')" data-filter="failed">Fallidos ({n_fail})</button>'
        f'<button class="filter-btn" onclick="filterBy(\'not-evaluable\')" data-filter="not-evaluable">No evaluables ({not_eval})</button>'
        '</div>'
    )


# ─── Table head ──────────────────────────────────────────────────────────────

def _build_thead() -> str:
    return (
        '<thead><tr>'
        '<th>Estado</th>'
        '<th>Traza</th>'
        '<th>Oferta</th>'
        '<th class="th-metric">¿La búsqueda encontró las skills esperadas?</th>'
        '<th class="th-metric">¿El top 3 incluye las skills esperadas?</th>'
        '<th class="th-metric">¿Solo se rankean candidatos recuperados?</th>'
        '<th class="th-metric">¿Sin términos prohibidos en la salida?</th>'
        '</tr></thead>'
    )


# ─── Full HTML assembler ──────────────────────────────────────────────────────

def _build_full_html(report: dict) -> str:
    det      = report.get("deterministic") or {}
    rows     = det.get("rows") or []
    traces   = report.get("traces") or {}
    llm_data = report.get("llm") or {}
    llm_by_id: dict[str, dict] = (
        {r["query_id"]: r.get("metrics", {}) for r in llm_data.get("rows", [])}
        if llm_data else {}
    )

    header_html   = _build_header(report)
    failure_html  = _build_failure_summary(report)
    filters_html  = _build_filters(report)
    thead_html    = _build_thead()

    tbody = "".join(
        _build_row(
            row       = r,
            trace     = traces.get(r["query_id"]),
            llm_scores= llm_by_id.get(r["query_id"]),
        )
        for r in rows
    )

    run = report.get("run", "—")

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Evaluación — {_e(run)}</title>
  <style>{_CSS}</style>
</head>
<body>
<div class="page">
  {header_html}
  {failure_html}
  <section class="trace-section">
    <h2 class="section-title">Trazas</h2>
    {filters_html}
    <div class="table-wrap">
      <table>
        {thead_html}
        <tbody>
{tbody}
        </tbody>
      </table>
    </div>
  </section>
</div>
<script>{_JS}</script>
</body>
</html>"""


# ─── Public API ───────────────────────────────────────────────────────────────

def build_html_report(run_dir: Path | None = None) -> Path:
    """Build report.html for a given run directory (defaults to latest)."""
    if run_dir is None:
        run_dir = latest_run_dir()
        if run_dir is None:
            raise RuntimeError("No evaluation run found.")

    report_path = results_dir(run_dir) / REPORT_JSON_FILE
    report: dict = {}
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))

    html = _build_full_html(report)

    out_path = results_dir(run_dir) / REPORT_HTML_FILE
    out_path.write_text(html, encoding="utf-8")
    return out_path


def build_index_html(runs_base: Path | None = None) -> Path:
    """Build/refresh index.html — a dashboard listing every evaluation run."""
    if runs_base is None:
        runs_base = RUNS_DIR

    run_dirs = (
        sorted(
            [d for d in runs_base.iterdir() if d.is_dir()],
            key=lambda d: d.name,
            reverse=True,
        )
        if runs_base.is_dir()
        else []
    )

    rows_html = ""
    det_keys  = [k for k, _, _ in _DET_METRICS]

    for run_dir in run_dirs:
        rp = results_dir(run_dir) / REPORT_JSON_FILE
        if not rp.exists():
            continue
        report   = json.loads(rp.read_text(encoding="utf-8"))
        run_id   = report.get("run", run_dir.name)
        gen_at   = (report.get("generated_at") or "")[:19].replace("T", " ")
        total    = report.get("traces_count", "—")
        has_llm  = report.get("llm") is not None
        det_rows = report.get("deterministic", {}).get("rows") or []
        n        = len(det_rows)
        if n:
            ok = sum(
                1 for r in det_rows
                if all(
                    (r.get("metrics") or {}).get(k, {}).get("passed", False)
                    for k in det_keys
                )
            )
            pr_rate = ok / n
            pr_str  = f"{pr_rate * 100:.0f}%"
            pr_cls  = "cell-yes" if pr_rate >= 0.9 else "cell-no"
            pr_html = f'<span class="{pr_cls}">{pr_str}</span>'
        else:
            pr_html = '<span class="cell-na">—</span>'

        llm_badge = (
            '<span class="badge badge-active">Sí</span>'
            if has_llm else
            '<span class="badge badge-neutral">No</span>'
        )
        report_link = f'<a href="runs/{run_dir.name}/results/{REPORT_HTML_FILE}">Abrir →</a>'

        rows_html += (
            f'<tr>'
            f'<td><code>{_e(run_id)}</code></td>'
            f'<td style="color:var(--muted);font-size:0.82rem">{_e(gen_at)}</td>'
            f'<td style="font-family:var(--mono)">{_e(total)}</td>'
            f'<td>{pr_html}</td>'
            f'<td>{llm_badge}</td>'
            f'<td>{report_link}</td>'
            f'</tr>\n'
        )

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>CandidateOfferMatching — Runs de Evaluación</title>
  <style>{_CSS}</style>
</head>
<body>
<div class="page">
  <header class="run-header">
    <h1 class="run-title">CandidateOfferMatching — Runs de Evaluación</h1>
  </header>
  <div class="table-wrap">
    <table class="idx-table">
      <thead>
        <tr>
          <th>Run</th><th>Generado</th><th>Trazas</th>
          <th>Tasa de aprobación</th><th>Juez LLM</th><th>Reporte</th>
        </tr>
      </thead>
      <tbody>
{rows_html}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>"""

    out_path = runs_base.parent / INDEX_FILE
    out_path.write_text(html, encoding="utf-8")
    return out_path


# Backward-compat aliases
write_run_html   = build_html_report
write_index_html = build_index_html


if __name__ == "__main__":
    import sys
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    p   = build_html_report(run_dir=run)
    print(f"HTML report: {p}")
    idx = build_index_html(runs_base=p.parent.parent.parent)
    print(f"Index: {idx}")

"""
field/schema.py — Pydantic v2 models for production trace ingestion.
"""
from __future__ import annotations
from pydantic import BaseModel, Field


class FieldRunMetadata(BaseModel):
    run_id: str
    timestamp: str
    dataset: str | None = None


class FieldCandidate(BaseModel):
    id: str
    name: str | None = None
    score: float | None = None


class FieldRankingEntry(BaseModel):
    rank: int
    candidate: FieldCandidate
    justification: str | None = None


class FieldTrace(BaseModel):
    meta: FieldRunMetadata
    query: str
    retrieved_candidates: list[FieldCandidate]
    ranking: list[FieldRankingEntry]
    raw: dict = Field(default_factory=dict)

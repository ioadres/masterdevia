from typing import Literal

from pydantic import AliasChoices, BaseModel, Field


class MatchCandidateOfferRequest(BaseModel):
    """Workflow input payload for matching an offer against applicant IDs."""

    offer: str
    candidate_ids: list[int] = Field(
        validation_alias=AliasChoices("candidate_ids", "candidateIds")
    )


class HypotheticalCV(BaseModel):
    """HyDE hypothetical CV — the structured ideal-candidate profile for an offer.

    The LLM emits these fields; the document string is assembled deterministically
    by ``to_document()`` so it mirrors the EXACT format of the indexed CVs
    (indexing.candidate.Candidate.to_document). This guarantees the hypothetical CV
    embeds into the same space as the corpus, instead of relying on the LLM to format
    a multi-line document inside a JSON string.

    Every field must be grounded in the offer. Empty fields are omitted from the
    assembled document (e.g. no location stated in the offer -> no ``Location:`` line).
    """

    profile: str = Field(
        default="",
        description=(
            "One-sentence professional profile of the ideal candidate, in candidate "
            "voice (e.g. 'Backend developer with experience in ...'). Grounded in the offer."
        ),
    )
    location: str = Field(
        default="",
        description=(
            "Location ONLY if the offer explicitly states one; empty otherwise. "
            "Never infer or invent a location."
        ),
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Hard skills / technologies stated in the offer.",
    )
    experience: list[str] = Field(
        default_factory=list,
        description=(
            "Concrete experiences the candidate HAS DONE, in candidate voice, "
            "expanding offer requirements into realistic CV phrasing. No invented seniority."
        ),
    )
    studies: list[str] = Field(
        default_factory=list,
        description="Education ONLY if the offer requires/implies a specific degree; empty otherwise.",
    )

    def to_document(self) -> str:
        """Assemble the hypothetical CV mirroring Candidate.to_document() format.

        Same labels, order, and separators as the indexed CV documents. Empty
        sections are omitted so ungrounded fields never leak a dangling label.
        Note: the corpus never populates ``extras`` (empty in all indexed CVs), so
        the hypothetical CV intentionally omits it to stay structurally aligned.
        """
        sections = [
            self.profile,
            f"Location: {self.location}" if self.location else "",
            f"Skills: {', '.join(self.skills)}" if self.skills else "",
            f"Experience: {'; '.join(self.experience)}" if self.experience else "",
            f"Studies: {'; '.join(self.studies)}" if self.studies else "",
        ]
        return "\n".join(s for s in sections if s)


class PreciseQuery(BaseModel):
    """Output schema for precise_agent — the BM25 lexical branch (1 of 3 LLM calls).

    Isolated into its own agent so the model focuses exclusively on lexical recall
    without the cognitive load of also producing the HyDE CV and the bonus terms in
    one shot. The single combined call was emitting malformed output (e.g. trailing
    empty items like "Mlops,,,"); a dedicated schema + prompt fixes the formatting.
    """

    precise_query: str = Field(
        description=(
            "Keyword-rich query targeting BM25 lexical matching. "
            "Extracts hard skills, technologies, role title, and seniority "
            "as exact terms from the offer. Core-only — no secondary skills. "
            "Comma-separated, MAX ~4 items, NO trailing/empty items."
        )
    )


class BonusQuery(BaseModel):
    """Output schema for bonus_agent — the tie-break branch (3 of 3 LLM calls).

    Runs AFTER precise_agent and semantic_agent (gated by a JoinNode) and reads
    both of their outputs from state, so it can emit ONLY the non-duplicated
    nice-to-haves that neither branch already covers.
    """

    bonus_query: str = Field(
        description=(
            "Tie-break query targeting secondary differentiators, "
            "nice-to-haves, adjacent skills, and transferable experience "
            "that complement but do NOT duplicate precise/semantic intents. "
            "Used only for bounded score boost on already-retrieved candidates."
        )
    )


class SearchQueries(BaseModel):
    """Assembled tri-query payload for retrieval and scoring.

    No longer produced by a single LLM call. It is assembled deterministically by
    the ``assemble`` FunctionNode from the three per-agent outputs (precise_agent,
    semantic_agent, bonus_agent). precise_query and semantic_query define the
    retrieval pool (2-way fan-out); bonus_query is used only as a post-merge
    tie-break boost — it never triggers a standalone retrieval branch. The
    downstream interface (search_parallel_node, state, trace) is unchanged.
    """

    precise_query: str = Field(
        description=(
            "Keyword-rich query targeting BM25 lexical matching. "
            "Extracts hard skills, technologies, role title, and seniority "
            "as exact terms from the offer. Core-only — no secondary skills."
        )
    )
    semantic_query: HypotheticalCV = Field(
        description=(
            "HyDE hypothetical CV for dense retrieval, as structured fields "
            "(profile, location, skills, experience, studies). Assembled via "
            "to_document() into a candidate-space pseudo-document and matched against "
            "real CVs by dense similarity only — document-to-document retrieval. Every "
            "field grounded in the offer; no invented seniority, skills, or location."
        ),
    )
    bonus_query: str = Field(
        description=(
            "Tie-break query targeting secondary differentiators, "
            "nice-to-haves, adjacent skills, and transferable experience "
            "that complement but do NOT duplicate precise/semantic intents. "
            "Used only for bounded score boost on already-retrieved candidates."
        )
    )


class Candidate(BaseModel):
    """A single candidate returned by the retrieval pipeline."""

    id: int
    score: float
    skills: list[str]
    location: str
    short_description: str = ""
    cv: str


class CandidateList(BaseModel):
    """Results from a single search execution. Source tracks query origin."""

    candidates: list[Candidate]
    query_source: Literal["precise", "semantic"] = Field(
        description="Which query produced this result set — for evaluation and tracking."
    )
    query_used: str = Field(
        description="The actual query string sent to the retrieval pipeline."
    )
    total_found: int


class BonusAuditEntry(BaseModel):
    """Per-candidate trace for post-rerank tie-zone reranking.

    Cross-encoder scores are never mutated; only ordering within a zone may change.
    Intra-zone ordering is determined by sparse_score (raw BM25) — no heuristic
    token overlap is recorded here because it does not reflect the actual mechanism.
    """

    candidate_id: int
    zone_id: int                                # 1-based index of the zone this candidate belongs to
    rank_before: int
    score_before: float                         # cross-encoder relevance score — immutable
    sparse_score: float = 0.0                   # raw BM25 score from Qdrant sparse retrieval
    rank_after: int


class BonusAuditReport(BaseModel):
    """Audit metadata describing tie-zone reranking applied after cross-encoder."""

    bonus_query: str
    epsilon: float                              # score-delta threshold for zone formation
    zones_formed: int                           # number of tie zones detected
    max_sparse_score: float = 0.0              # max BM25 score across all zone retrievals
    bonus_method: str = "tie_zone_rerank"       # scoring mechanism identifier
    candidates_reordered: int
    entries: list[BonusAuditEntry]

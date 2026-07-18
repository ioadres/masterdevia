from dataclasses import dataclass, field


@dataclass
class CandidateResult:
    """DTO returned by retrieval — what the agent needs to answer the recruiter."""

    id: int
    score: float
    raw_text: str
    skills: list[str] = field(default_factory=list)
    location: str = ""
    first_name: str = ""
    last_name: str = ""
    short_description: str = ""

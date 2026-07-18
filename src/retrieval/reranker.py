from dataclasses import dataclass, field
import httpx
from cohere import ClientV2
from .settings import settings
from .candidate import CandidateResult


def _create_cohere_client() -> ClientV2:
    return ClientV2(
        api_key=settings.COHERE_API_KEY,
        httpx_client=httpx.Client(verify=settings.SSL_VERIFY, timeout=120.0),
    )


@dataclass
class Reranker:
    """Stage 2: Cohere Rerank cross-encoder. Reorders candidates by relevance."""

    client: ClientV2 = field(default_factory=_create_cohere_client)

    def rerank(self, query: str, candidates: list[CandidateResult], top_k: int = 10) -> list[CandidateResult]:
        if not candidates:
            return []

        results = self.client.rerank(
            model="rerank-multilingual-v3.0",
            query=query,
            documents=[c.raw_text for c in candidates],
            top_n=top_k,
        )

        return [
            CandidateResult(
                id=candidates[r.index].id,
                score=r.relevance_score,
                raw_text=candidates[r.index].raw_text,
                skills=candidates[r.index].skills,
                location=candidates[r.index].location,
                first_name=candidates[r.index].first_name,
                last_name=candidates[r.index].last_name,
            )
            for r in results.results
        ]

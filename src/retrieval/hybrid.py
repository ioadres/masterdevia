from dataclasses import dataclass, field
from qdrant_client import QdrantClient, models
from .settings import settings
from .candidate import CandidateResult
from .query_dense_embed import QueryDenseEmbedder
from .query_sparse_embed import QuerySparseEmbedder

COLLECTION_NAME = "candidates"


def _create_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        https=True,
        verify=settings.SSL_VERIFY,
    )


@dataclass
class HybridSearch:
    """Stage 1: embed query + search Qdrant filtered by candidate IDs."""

    client: QdrantClient = field(default_factory=_create_qdrant_client)
    query_dense_embedder: QueryDenseEmbedder = field(default_factory=QueryDenseEmbedder)
    query_sparse_embedder: QuerySparseEmbedder = field(default_factory=QuerySparseEmbedder)
    collection_name: str = COLLECTION_NAME

    def search(self, query: str, candidate_ids: list[int], top_k: int = 20, dense_prefetch_limit: int = 50, sparse_prefetch_limit: int = 50) -> list[CandidateResult]:
        query_dense_vector = self.query_dense_embedder.embed(query)
        query_sparse_vector = self.query_sparse_embedder.embed(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query_filter=models.Filter(
                must=[
                    models.HasIdCondition(has_id=candidate_ids)
                ]
            ),
            prefetch=[
                models.Prefetch(
                    query=query_dense_vector,
                    using="dense",
                    limit=dense_prefetch_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(indices=query_sparse_vector.indices.tolist(), values=query_sparse_vector.values.tolist()),
                    using="sparse",
                    limit=sparse_prefetch_limit
                )
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=60)),
            limit=top_k,
            with_payload=True,
        )

        return [
            CandidateResult(
                id=point.id,
                score=point.score,
                raw_text=point.payload.get("raw_text", ""),
                skills=point.payload.get("skills", []),
                location=point.payload.get("location", ""),
                first_name=point.payload.get("first_name", ""),
                last_name=point.payload.get("last_name", ""),
                short_description=point.payload.get("short_description", ""),
            )
            for point in results.points
        ]

    def search_dense(self, query: str, candidate_ids: list[int], top_k: int = 20, dense_prefetch_limit: int = 50, input_type: str = "search_document") -> list[CandidateResult]:
        """Dense-only retrieval — used for the HyDE semantic branch.

        The hypothetical CV is embedded as a pseudo-document (input_type=
        "search_document" by default) and matched against real CVs purely by dense
        similarity. Sparse/BM25 is intentionally skipped: a generated CV is verbose
        prose and would inject hallucinated tokens into lexical matching.
        """
        query_dense_vector = self.query_dense_embedder.embed(query, input_type=input_type)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_dense_vector,
            using="dense",
            query_filter=models.Filter(
                must=[
                    models.HasIdCondition(has_id=candidate_ids)
                ]
            ),
            limit=top_k,
            with_payload=True,
        )

        return [
            CandidateResult(
                id=point.id,
                score=point.score,
                raw_text=point.payload.get("raw_text", ""),
                skills=point.payload.get("skills", []),
                location=point.payload.get("location", ""),
                first_name=point.payload.get("first_name", ""),
                last_name=point.payload.get("last_name", ""),
                short_description=point.payload.get("short_description", ""),
            )
            for point in results.points
        ]

    def search_sparse(self, query: str, candidate_ids: list[int], sparse_prefetch_limit:int = 20) -> list[CandidateResult]:
        query_sparse_vector = self.query_sparse_embedder.embed(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=query_sparse_vector.indices.tolist(),
                values=query_sparse_vector.values.tolist(),
            ),
            using="sparse",
            query_filter=models.Filter(
                must=[
                    models.HasIdCondition(has_id=candidate_ids)
                ]
            ),
            limit=sparse_prefetch_limit,
            with_payload=True,
        )

        return [
            CandidateResult(
                id=point.id,
                score=point.score,
                raw_text=point.payload.get("raw_text", ""),
                skills=point.payload.get("skills", []),
                location=point.payload.get("location", ""),
                first_name=point.payload.get("first_name", ""),
                last_name=point.payload.get("last_name", ""),
                short_description=point.payload.get("short_description", ""),
            )
            for point in results.points
        ]

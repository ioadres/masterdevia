from dataclasses import dataclass, field
from qdrant_client import QdrantClient, models
from .settings import settings
from .candidate import Candidate
from fastembed import SparseTextEmbedding


DENSE_DIM = 1024


def _create_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        https=True,
        verify=settings.SSL_VERIFY,
    )


sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

@dataclass
class VectorStore:
    client: QdrantClient = field(default_factory=_create_qdrant_client)

    def delete_collection(self, collection: str):
        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)

    def create_collection(self, collection: str):
        self.client.create_collection(
            collection_name=collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=DENSE_DIM,
                    distance=models.Distance.DOT,
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )

    def upsert_candidates(
        self,
        candidates: list[Candidate],
        dense_embeddings: list[list[float]],
        collection_name: str,
    ):
        sparse_embeddings = list(sparse_model.embed([c.to_document() for c in candidates]))

        sparse_vectors = [
            models.SparseVector(indices=se.indices.tolist(), values=se.values.tolist())
            for se in sparse_embeddings
        ]

        points = [
            models.PointStruct(
                id=candidate.id,
                payload={
                    "first_name": candidate.first_name,
                    "last_name": candidate.last_name,
                    "skills": candidate.skills,
                    "location": candidate.location,
                    "raw_text": candidate.to_document(),
                },
                vector={
                    "dense": dense_embedding,
                    "sparse": sparse_vector,
                }
            )
            for candidate, dense_embedding, sparse_vector in zip(candidates, dense_embeddings, sparse_vectors)
        ]

        self.client.upsert(
            collection_name=collection_name,
            points=points,
        )

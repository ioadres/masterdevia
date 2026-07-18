import time
from dataclasses import dataclass, field
from .candidate import Candidate
from .document_embed import DocumentEmbedder
from .vector_store import VectorStore

COLLECTION_NAME = "candidates"
BATCH_SIZE = 96  # Cohere embed limit per request
RATE_LIMIT_DELAY = 20  # seconds between batches (Cohere trial: 100K tokens/min)


@dataclass
class IndexingPipeline:
    """
    Orchestrates the indexing flow: Candidate → embed → store in Qdrant.

    Inspired by Haystack's pipeline pattern: this class composes components
    (embedder, vector_store) without owning their logic.
    """

    embedder: DocumentEmbedder = field(default_factory=DocumentEmbedder)
    vector_store: VectorStore = field(default_factory=VectorStore)
    collection_name: str = COLLECTION_NAME

    def setup(self):
        """Creates the collection if it doesn't exist. Call once before first run."""
        self.vector_store.create_collection(self.collection_name)

    def run(self, candidates: list[Candidate]):
        """
        Indexes a list of candidates into Qdrant.

        Handles batching to respect Cohere's 96-text limit per request.
        Adds delay between batches to respect rate limits (100K tokens/min on trial).
        """
        total_batches = (len(candidates) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num, i in enumerate(range(0, len(candidates), BATCH_SIZE), 1):
            batch = candidates[i : i + BATCH_SIZE]
            embeddings = self.embedder.embed(batch)
            self.vector_store.upsert_candidates(
                candidates=batch,
                dense_embeddings=embeddings,
                collection_name=self.collection_name,
            )
            print(f"\r  Batch {batch_num}/{total_batches} — {i + len(batch)}/{len(candidates)} indexed", end="")

            if batch_num < total_batches:
                time.sleep(RATE_LIMIT_DELAY)

        print(f"\n  Done: {len(candidates)} candidates indexed.")
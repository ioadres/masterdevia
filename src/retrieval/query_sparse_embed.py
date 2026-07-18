from dataclasses import dataclass, field
from .settings import settings
from fastembed import SparseTextEmbedding,SparseEmbedding



def _create_cohere_client() -> SparseTextEmbedding:
    return SparseTextEmbedding(model_name="Qdrant/bm25")


@dataclass
class QuerySparseEmbedder:
    """Embeds search queries using Cohere (input_type=search_query)."""

    client: SparseTextEmbedding = field(default_factory=_create_cohere_client)

    def embed(self, query: str) -> SparseEmbedding:        
        response = list(self.client.embed([query]))[0]
        return response

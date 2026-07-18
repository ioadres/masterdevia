from dataclasses import dataclass, field
from cohere import ClientV2
from .settings import settings
from .candidate import Candidate


def _create_cohere_client() -> ClientV2:
    return ClientV2(api_key=settings.COHERE_API_KEY)


@dataclass
class DocumentEmbedder:
    client: ClientV2 = field(default_factory=_create_cohere_client)

    def embed(self, candidates: list[Candidate]) -> list[list[float]]:
        documents = [candidate.to_document() for candidate in candidates]

        response = self.client.embed(
            model="embed-multilingual-v3.0",
            input_type="search_document",
            texts=documents,
            embedding_types=["float"]
        )

        return response.embeddings.float_
        




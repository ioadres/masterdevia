from dataclasses import dataclass, field
import httpx
from cohere import ClientV2
from .settings import settings


def _create_cohere_client() -> ClientV2:
    return ClientV2(
        api_key=settings.COHERE_API_KEY,
        httpx_client=httpx.Client(verify=settings.SSL_VERIFY, timeout=120.0),
    )


@dataclass
class QueryDenseEmbedder:
    """Embeds search text with Cohere.

    input_type defaults to "search_query" for normal query embedding. For HyDE
    (embedding a hypothetical CV as a pseudo-document), pass "search_document" so
    the vector lands in the same space as the indexed CVs.
    """

    client: ClientV2 = field(default_factory=_create_cohere_client)

    def embed(self, query: str, input_type: str = "search_query") -> list[float]:
        response = self.client.embed(
            model="embed-multilingual-v3.0",
            input_type=input_type,
            texts=[query],
            embedding_types=["float"],
        )
        return response.embeddings.float_[0]

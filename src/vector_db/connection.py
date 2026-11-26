"""Open the vector store for ingest.py and main.py, with errors that say what to fix.

Two different things can fail at startup and need different remedies:
loading the embedding model (downloaded on first use) and reaching Qdrant.
"""

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from vector_db.embeddings import EmbeddingModel
from vector_db.qdrant_db_client import QdrantDbClient


class VectorStoreSetupError(Exception):
    """The store cannot be opened; the message names the remedy."""


def connect_vector_store(qdrant_url: str, embedding_model_name: str) -> tuple[QdrantDbClient, EmbeddingModel]:
    try:
        embedding_model = EmbeddingModel(embedding_model_name)
    except Exception as error:
        # A bad name and a failed download raise different errors; the
        # remedy is the same: check the name in config.toml and the network.
        raise VectorStoreSetupError(
            f"could not load the embedding model {embedding_model_name} ({error}). "
            "The first run downloads it (about 70 MB), so it needs internet access once; "
            "check [embedding] model in config.toml."
        ) from error
    try:
        vector_store = QdrantDbClient(QdrantClient(url=qdrant_url), embedding_model)
    except ResponseHandlingException as error:
        raise VectorStoreSetupError(
            f"cannot reach Qdrant at {qdrant_url} ({error}). Start it with: docker compose up -d"
        ) from error
    except UnexpectedResponse as error:
        raise VectorStoreSetupError(f"Qdrant at {qdrant_url} rejected the request ({error}).") from error
    return vector_store, embedding_model

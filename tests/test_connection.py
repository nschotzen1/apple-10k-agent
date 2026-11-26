import httpx
import pytest
from qdrant_client.http.exceptions import UnexpectedResponse

from vector_db.connection import VectorStoreSetupError, connect_vector_store

MODEL = "BAAI/bge-small-en-v1.5"
# Nothing listens here, so the connection is refused at once.
CLOSED_PORT_URL = "http://localhost:6399"


def test_unknown_embedding_model_is_reported_as_a_model_problem():
    with pytest.raises(VectorStoreSetupError, match="could not load the embedding model no-such/model"):
        connect_vector_store(CLOSED_PORT_URL, "no-such/model")


def test_unreachable_qdrant_says_how_to_start_it():
    with pytest.raises(VectorStoreSetupError, match="cannot reach Qdrant at http://localhost:6399.*docker compose up -d"):
        connect_vector_store(CLOSED_PORT_URL, MODEL)


def test_qdrant_rejecting_a_request_is_reported_as_such(monkeypatch):
    # Needs no server: the store's constructor fails as a running Qdrant
    # would on a bad request (e.g. an existing collection with other settings).
    def rejecting_store(*arguments):
        raise UnexpectedResponse(400, "Bad Request", b"wrong vector size", httpx.Headers())

    monkeypatch.setattr("vector_db.connection.QdrantDbClient", rejecting_store)

    with pytest.raises(VectorStoreSetupError, match="rejected the request"):
        connect_vector_store(CLOSED_PORT_URL, MODEL)

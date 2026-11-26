import pytest

from vector_db.connection import VectorStoreSetupError, connect_vector_store

MODEL = "BAAI/bge-small-en-v1.5"
# Nothing listens here, so the connection is refused at once.
CLOSED_PORT_URL = "http://localhost:6399"

# The Qdrant client also warns that it cannot check the absent server's
# version; it can fire after the test ends, so the filter covers the file.
pytestmark = pytest.mark.filterwarnings("ignore:Failed to obtain server version")


def test_unknown_embedding_model_is_reported_as_a_model_problem():
    with pytest.raises(VectorStoreSetupError, match="could not load the embedding model no-such/model"):
        connect_vector_store(CLOSED_PORT_URL, "no-such/model")


def test_unreachable_qdrant_says_how_to_start_it():
    with pytest.raises(VectorStoreSetupError, match="cannot reach Qdrant at http://localhost:6399.*docker compose up -d"):
        connect_vector_store(CLOSED_PORT_URL, MODEL)

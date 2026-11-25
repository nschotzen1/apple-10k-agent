import math

import pytest

from vector_db.embeddings import EmbeddingModel

MODEL_NAME = "BAAI/bge-small-en-v1.5"


@pytest.fixture(scope="module")
def embedding_model() -> EmbeddingModel:
    # Loading takes a few seconds (and downloads ~70 MB the first time).
    return EmbeddingModel(MODEL_NAME)


def cosine_similarity(first: list[float], second: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(first, second))
    return dot_product / (math.hypot(*first) * math.hypot(*second))


def test_max_tokens_is_the_models_own_limit(embedding_model):
    assert embedding_model.max_tokens == 512


def test_token_count_includes_the_two_special_tokens_the_model_adds(embedding_model):
    # "hello" is one token; the model wraps every text in [CLS] ... [SEP].
    assert embedding_model.count_tokens("hello") == 3


def test_token_count_is_not_cut_off_at_the_model_limit(embedding_model):
    long_text = "revenue " * 1000

    assert embedding_model.count_tokens(long_text) > embedding_model.max_tokens


def test_counting_does_not_change_how_the_model_truncates(embedding_model):
    embedding_model.count_tokens("revenue " * 1000)

    assert embedding_model.count_tokens("hello") == 3
    assert len(embedding_model.embed(["revenue " * 1000])[0]) == 384


def test_embeddings_have_384_numbers_each(embedding_model):
    vectors = embedding_model.embed(["Total net sales", "Research and development"])

    assert [len(vector) for vector in vectors] == [384, 384]
    assert embedding_model.vector_size == 384


def test_similar_meaning_gives_closer_vectors(embedding_model):
    margin_risk, margin_question, headquarters = embedding_model.embed(
        [
            "Gross margins will be subject to volatility and downward pressure.",
            "What reasons are given for margin pressure?",
            "The Company's headquarters are located in Cupertino, California.",
        ]
    )

    assert cosine_similarity(margin_risk, margin_question) > cosine_similarity(margin_risk, headquarters)

import pytest

from config import ModelPrices
from cost import cost_usd
from llm_clients.llm_client import TokenUsage

OPUS_PRICES = ModelPrices(input=4.0, output=20.0, cache_read=0.2, cache_write=5.0)


def test_each_kind_of_token_is_charged_at_its_own_price():
    # Anthropic counts cached input separately from input_tokens, so the four never overlap.
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=2_000_000, cache_creation_input_tokens=200_000)

    assert cost_usd(usage, OPUS_PRICES) == pytest.approx(4.0 + 2.0 + 0.4 + 1.0)


def test_no_tokens_cost_nothing():
    assert cost_usd(TokenUsage(0, 0, 0, 0), OPUS_PRICES) == 0

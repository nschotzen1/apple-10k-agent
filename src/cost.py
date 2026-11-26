"""What one model call cost, from its token counts and the configured prices."""

from config import ModelPrices
from llm_clients.llm_client import TokenUsage

TOKENS_PER_PRICE_UNIT = 1_000_000  # prices are per million tokens


def cost_usd(usage: TokenUsage, prices: ModelPrices) -> float:
    # Anthropic reports cached input apart from input_tokens, so each token
    # is counted once, at its own price.
    dollars_times_million = (
        usage.input_tokens * prices.input
        + usage.output_tokens * prices.output
        + usage.cache_read_input_tokens * prices.cache_read
        + usage.cache_creation_input_tokens * prices.cache_write
    )
    return dollars_times_million / TOKENS_PER_PRICE_UNIT

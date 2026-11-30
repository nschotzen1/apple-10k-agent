"""Load the tunable settings in config.toml into one read-only settings object.

Secrets (API keys) are not here: they come from environment variables / .env.
Settings are added as each feature needs them, not up front.
"""

import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_PATH = Path(__file__).parent.parent / "config.toml"


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str


@dataclass(frozen=True)
class VectorDbSettings:
    qdrant_url: str


@dataclass(frozen=True)
class ToolSettings:
    # Tool names in the order the model sees them; see tools/registry.py.
    enabled: list[str]


@dataclass(frozen=True)
class ModelPrices:
    # US dollars per million tokens, copied from Anthropic's pricing page:
    # no API returns prices.
    input: float
    output: float
    cache_read: float
    cache_write: float


@dataclass(frozen=True)
class AgentSettings:
    model: str
    effort: str
    refusal_fallback: bool
    max_cost_per_question_usd: float
    max_tool_rounds: int
    # Keyed by model id, so switching model is a one-line edit.
    prices: dict[str, ModelPrices]


@dataclass(frozen=True)
class Settings:
    embedding: EmbeddingSettings
    vector_db: VectorDbSettings
    tools: ToolSettings
    agent: AgentSettings


class SettingsError(Exception):
    """config.toml is missing or wrong; the message names what to fix."""


def load_settings(config_path: Path = CONFIG_PATH) -> Settings:
    if not config_path.exists():
        raise SettingsError(f"No settings file at {config_path}; copy config.toml from the repository.")
    try:
        with config_path.open("rb") as config_file:
            raw_settings = tomllib.load(config_file)
    except tomllib.TOMLDecodeError as error:
        raise SettingsError(f"{config_path} is not valid TOML: {error}.") from error

    embedding = EmbeddingSettings(model=_required(raw_settings, "embedding", "model"))
    vector_db = VectorDbSettings(qdrant_url=_required(raw_settings, "vector_db", "qdrant_url"))
    tools = ToolSettings(enabled=_required(raw_settings, "tools", "enabled"))
    agent = _agent_settings(raw_settings)
    return Settings(embedding=embedding, vector_db=vector_db, tools=tools, agent=agent)


def load_settings_or_exit(config_path: Path = CONFIG_PATH) -> Settings:
    """For the command-line entry points: a settings problem ends the program
    with its one-line message instead of a traceback."""
    try:
        return load_settings(config_path)
    except SettingsError as error:
        sys.exit(f"Setup problem: {error}")


def _agent_settings(raw_settings: dict) -> AgentSettings:
    prices = {
        model: ModelPrices(**model_prices) for model, model_prices in _required(raw_settings, "agent", "prices").items()
    }
    agent = AgentSettings(
        model=_required(raw_settings, "agent", "model"),
        effort=_required(raw_settings, "agent", "effort"),
        refusal_fallback=_required(raw_settings, "agent", "refusal_fallback"),
        max_cost_per_question_usd=_required(raw_settings, "agent", "max_cost_per_question_usd"),
        max_tool_rounds=_required(raw_settings, "agent", "max_tool_rounds"),
        prices=prices,
    )
    if agent.model not in prices:
        # Without prices the cost cap cannot work; say so before any question.
        raise SettingsError(f"config.toml has no prices for {agent.model}; add [agent.prices.{agent.model}].")
    return agent


def _required(raw_settings: dict, table: str, key: str):
    # Fail at startup with the setting's full name, rather than with a
    # KeyError deep inside ingestion.
    try:
        return raw_settings[table][key]
    except KeyError:
        raise SettingsError(f"Missing setting {table}.{key} in config.toml.") from None

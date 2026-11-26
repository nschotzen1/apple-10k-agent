"""Load the tunable settings in config.toml into one read-only settings object.

Secrets (API keys) are not here: they come from environment variables / .env.
Settings are added as each feature needs them, not up front.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_PATH = Path(__file__).parent.parent / "config.toml"


@dataclass(frozen=True)
class HeadingValidationSettings:
    use_jev: bool
    jev_model: str
    min_confidence_to_override_rules: float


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
class Settings:
    heading_validation: HeadingValidationSettings
    embedding: EmbeddingSettings
    vector_db: VectorDbSettings
    tools: ToolSettings


def load_settings(config_path: Path = CONFIG_PATH) -> Settings:
    if not config_path.exists():
        raise FileNotFoundError(f"No settings file at {config_path}; copy config.toml from the repository.")
    with config_path.open("rb") as config_file:
        raw_settings = tomllib.load(config_file)

    heading_validation = HeadingValidationSettings(
        use_jev=_required(raw_settings, "heading_validation", "use_jev"),
        jev_model=_required(raw_settings, "heading_validation", "jev_model"),
        min_confidence_to_override_rules=_required(raw_settings, "heading_validation", "min_confidence_to_override_rules"),
    )
    if not 0 <= heading_validation.min_confidence_to_override_rules <= 1:
        raise ValueError("heading_validation.min_confidence_to_override_rules must be between 0 and 1.")
    embedding = EmbeddingSettings(model=_required(raw_settings, "embedding", "model"))
    vector_db = VectorDbSettings(qdrant_url=_required(raw_settings, "vector_db", "qdrant_url"))
    tools = ToolSettings(enabled=_required(raw_settings, "tools", "enabled"))
    return Settings(heading_validation=heading_validation, embedding=embedding, vector_db=vector_db, tools=tools)


def _required(raw_settings: dict, table: str, key: str):
    # Fail at startup with the setting's full name, rather than with a
    # KeyError deep inside ingestion.
    try:
        return raw_settings[table][key]
    except KeyError:
        raise ValueError(f"Missing setting {table}.{key} in config.toml.") from None

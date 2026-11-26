from pathlib import Path

import pytest

from config import CONFIG_PATH, load_settings


def write_config(tmp_path: Path, text: str) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(text)
    return config_path


VALID_CONFIG = """
[heading_validation]
use_jev = true
jev_model = "jev-1.14.0"
min_confidence_to_override_rules = 0.7

[embedding]
model = "BAAI/bge-small-en-v1.5"

[vector_db]
qdrant_url = "http://localhost:6333"

[tools]
enabled = ["search_10k", "calculator"]
"""


def test_repository_config_file_loads():
    settings = load_settings(CONFIG_PATH)

    assert settings.heading_validation.jev_model == "jev-1.14.0"


def test_heading_validation_values_are_read(tmp_path):
    settings = load_settings(write_config(tmp_path, VALID_CONFIG))

    assert settings.heading_validation.use_jev is True
    assert settings.heading_validation.jev_model == "jev-1.14.0"
    assert settings.heading_validation.min_confidence_to_override_rules == 0.7


def test_embedding_model_is_read(tmp_path):
    settings = load_settings(write_config(tmp_path, VALID_CONFIG))

    assert settings.embedding.model == "BAAI/bge-small-en-v1.5"


def test_qdrant_url_is_read(tmp_path):
    settings = load_settings(write_config(tmp_path, VALID_CONFIG))

    assert settings.vector_db.qdrant_url == "http://localhost:6333"


def test_enabled_tools_are_read(tmp_path):
    settings = load_settings(write_config(tmp_path, VALID_CONFIG))

    assert settings.tools.enabled == ["search_10k", "calculator"]


def test_missing_setting_is_named_in_the_error(tmp_path):
    config_path = write_config(tmp_path, VALID_CONFIG.replace('jev_model = "jev-1.14.0"\n', ""))

    with pytest.raises(ValueError, match="heading_validation.jev_model"):
        load_settings(config_path)


def test_confidence_threshold_outside_0_to_1_is_rejected(tmp_path):
    config_path = write_config(tmp_path, VALID_CONFIG.replace("0.7", "70"))

    with pytest.raises(ValueError, match="between 0 and 1"):
        load_settings(config_path)


def test_missing_config_file_says_where_it_looked(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.toml"):
        load_settings(tmp_path / "config.toml")

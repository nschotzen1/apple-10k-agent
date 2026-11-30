from pathlib import Path

import pytest

from config import CONFIG_PATH, ModelPrices, SettingsError, load_settings, load_settings_or_exit


def write_config(tmp_path: Path, text: str) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(text)
    return config_path


VALID_CONFIG = """
[embedding]
model = "BAAI/bge-small-en-v1.5"

[vector_db]
qdrant_url = "http://localhost:6333"

[tools]
enabled = ["search_10k", "calculator"]

[agent]
model = "claude-opus-5-5"
effort = "high"
refusal_fallback = true
max_cost_per_question_usd = 0.5
max_tool_rounds = 10

[agent.prices.claude-opus-5-5]
input = 4.0
output = 20.0
cache_read = 0.2
cache_write = 5.0
"""


def test_repository_config_file_loads():
    settings = load_settings(CONFIG_PATH)

    assert settings.embedding.model == "BAAI/bge-small-en-v1.5"


def test_embedding_model_is_read(tmp_path):
    settings = load_settings(write_config(tmp_path, VALID_CONFIG))

    assert settings.embedding.model == "BAAI/bge-small-en-v1.5"


def test_qdrant_url_is_read(tmp_path):
    settings = load_settings(write_config(tmp_path, VALID_CONFIG))

    assert settings.vector_db.qdrant_url == "http://localhost:6333"


def test_enabled_tools_are_read(tmp_path):
    settings = load_settings(write_config(tmp_path, VALID_CONFIG))

    assert settings.tools.enabled == ["search_10k", "calculator"]


def test_agent_settings_and_prices_are_read(tmp_path):
    agent = load_settings(write_config(tmp_path, VALID_CONFIG)).agent

    assert (agent.model, agent.effort, agent.refusal_fallback) == ("claude-opus-5-5", "high", True)
    assert (agent.max_cost_per_question_usd, agent.max_tool_rounds) == (0.5, 10)
    assert agent.prices["claude-opus-5-5"] == ModelPrices(input=4.0, output=20.0, cache_read=0.2, cache_write=5.0)


def test_model_without_prices_is_rejected_at_startup(tmp_path):
    config_path = write_config(tmp_path, VALID_CONFIG.replace('model = "claude-opus-5-5"', 'model = "claude-sonnet-5-5"'))

    with pytest.raises(SettingsError, match="no prices for claude-sonnet-5-5"):
        load_settings(config_path)


def test_missing_setting_is_named_in_the_error(tmp_path):
    config_path = write_config(tmp_path, VALID_CONFIG.replace('qdrant_url = "http://localhost:6333"\n', ""))

    with pytest.raises(SettingsError, match="vector_db.qdrant_url"):
        load_settings(config_path)


def test_missing_config_file_says_where_it_looked(tmp_path):
    with pytest.raises(SettingsError, match="config.toml"):
        load_settings(tmp_path / "config.toml")


def test_config_that_is_not_valid_toml_is_a_settings_error(tmp_path):
    config_path = write_config(tmp_path, "[agent\nmodel = ")

    with pytest.raises(SettingsError, match="not valid TOML"):
        load_settings(config_path)


def test_entry_points_turn_a_settings_problem_into_one_line(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        load_settings_or_exit(tmp_path / "config.toml")

    assert str(exit_info.value).startswith("Setup problem: No settings file")


def test_setting_of_the_wrong_type_is_named_at_startup(tmp_path):
    # "10" in quotes is text; it would only fail mid-question, inside the agent loop.
    config_path = write_config(tmp_path, VALID_CONFIG.replace("max_tool_rounds = 10", 'max_tool_rounds = "10"'))

    with pytest.raises(SettingsError, match="agent.max_tool_rounds must be a whole number"):
        load_settings(config_path)


def test_a_whole_number_is_accepted_where_a_decimal_is_expected(tmp_path):
    config_path = write_config(tmp_path, VALID_CONFIG.replace("max_cost_per_question_usd = 0.5", "max_cost_per_question_usd = 1"))

    assert load_settings(config_path).agent.max_cost_per_question_usd == 1


def test_price_block_missing_a_price_is_named(tmp_path):
    config_path = write_config(tmp_path, VALID_CONFIG.replace("cache_write = 5.0\n", ""))

    with pytest.raises(SettingsError, match=r"agent.prices.claude-opus-5-5.cache_write"):
        load_settings(config_path)

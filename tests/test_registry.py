import pytest

from tools.registry import TOOL_NAMES, build_tools
from tools.tool import TOOL_DESCRIPTIONS_DIR


class UnusedVectorStore:
    """Building tools must not touch the store; only running them does."""


def test_every_tool_has_exactly_one_description_file_and_no_file_is_orphaned():
    description_names = {path.stem for path in TOOL_DESCRIPTIONS_DIR.glob("*.txt")}

    assert description_names == set(TOOL_NAMES)


def test_enabled_tools_are_built_in_the_configured_order():
    tools = build_tools(["calculator", "search_10k"], UnusedVectorStore(), tavily_client=None)

    assert [tool.name for tool in tools] == ["calculator", "search_10k"]


def test_all_tools_can_be_enabled():
    tools = build_tools(list(TOOL_NAMES), UnusedVectorStore(), tavily_client=None)

    assert [tool.name for tool in tools] == list(TOOL_NAMES)


def test_unknown_tool_name_fails_at_startup_naming_the_known_ones():
    with pytest.raises(ValueError, match="calculater.*calculator"):
        build_tools(["calculater"], UnusedVectorStore(), tavily_client=None)


def test_tools_enabled_in_the_repository_config_all_exist():
    # Guards config.toml against a typo or a renamed tool.
    from config import load_settings

    build_tools(load_settings().tools.enabled, UnusedVectorStore(), tavily_client=None)

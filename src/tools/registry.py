"""The one place that lists the agent's tools.

Adding a tool: write its class in tools/, its description in
prompts/tools/<name>.txt, add one line to TOOL_FACTORIES, and enable it in
config.toml [tools]. Listed explicitly, not discovered by scanning files,
so a reader sees every tool here.
"""

from collections.abc import Callable

from tavily import TavilyClient

from tools.calculator import Calculator
from tools.document_qa import ListSubsections, ReadSubsection, Search10k
from tools.tavily_search import TavilySearch
from tools.tool import Tool
from vector_db.vector_store import VectorStore

# Each factory gets every dependency and takes the ones its tool needs.
TOOL_FACTORIES: dict[str, Callable[[VectorStore, TavilyClient | None], Tool]] = {
    "search_10k": lambda vector_store, tavily_client: Search10k(vector_store),
    "list_10k_subsections": lambda vector_store, tavily_client: ListSubsections(vector_store),
    "read_10k_subsection": lambda vector_store, tavily_client: ReadSubsection(vector_store),
    "tavily_search": lambda vector_store, tavily_client: TavilySearch(tavily_client),
    "calculator": lambda vector_store, tavily_client: Calculator(),
}
TOOL_NAMES = tuple(TOOL_FACTORIES)


def build_tools(enabled: list[str], vector_store: VectorStore, tavily_client: TavilyClient | None) -> list[Tool]:
    unknown = [name for name in enabled if name not in TOOL_FACTORIES]
    if unknown:
        # Fail at startup: a typo in config.toml would otherwise silently drop a tool.
        raise ValueError(f"Unknown tool(s) {unknown} in config.toml [tools]; known tools: {list(TOOL_NAMES)}.")
    return [TOOL_FACTORIES[name](vector_store, tavily_client) for name in enabled]

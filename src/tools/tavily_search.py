"""Web search through Tavily, for what the 10-K cannot say: competitors'
figures, current prices, news since the filing. The only module that
imports tavily.
"""

import os

import requests
from tavily import TavilyClient
from tavily.errors import BadRequestError, ForbiddenError, InvalidAPIKeyError, TimeoutError, UsageLimitExceededError

from tools.tool import ToolResult, load_tool_description

API_KEY_VARIABLE = "TAVILY_API_KEY"

# "basic" costs 1 credit per search (free tier: 1,000 a month); "advanced" costs 2.
SEARCH_DEPTH = "basic"
# Five results give several sources to compare without flooding the context.
MAX_RESULTS = 5
# A snippet is evidence for one figure, not a whole article.
MAX_SNIPPET_CHARACTERS = 1500

# Tavily's own errors share no base class; requests' errors cover the network.
SEARCH_ERRORS = (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    TimeoutError,
    UsageLimitExceededError,
    requests.exceptions.RequestException,
)


class TavilySearch:
    name = "tavily_search"
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "A web search query, e.g. 'Microsoft gross margin fiscal 2026'."}},
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, tavily_client: TavilyClient | None):
        # None when no API key is set: the agent still answers 10-K questions,
        # and a web search reports why it is unavailable.
        self.description = load_tool_description(self.name)
        self._tavily_client = tavily_client

    def run(self, tool_input: dict) -> ToolResult:
        if self._tavily_client is None:
            return ToolResult(f"Web search is unavailable: {API_KEY_VARIABLE} is not set.", is_error=True)
        try:
            response = self._tavily_client.search(
                query=tool_input["query"], search_depth=SEARCH_DEPTH, max_results=MAX_RESULTS
            )
        except SEARCH_ERRORS as error:
            return ToolResult(f"Web search failed ({type(error).__name__}: {error}).", is_error=True)
        results = response.get("results", [])
        if not results:
            return ToolResult("No web results for this query.")
        return ToolResult("\n\n".join(_format_result(rank, result) for rank, result in enumerate(results, start=1)))


def tavily_search_from_environment() -> TavilySearch:
    api_key = os.environ.get(API_KEY_VARIABLE)
    return TavilySearch(TavilyClient(api_key=api_key) if api_key else None)


def _format_result(rank: int, result: dict) -> str:
    # The date lets the agent state how current an external figure is.
    published = f"published {result['published_date']}" if result.get("published_date") else "date not given"
    snippet = result.get("content", "")
    if len(snippet) > MAX_SNIPPET_CHARACTERS:
        snippet = snippet[:MAX_SNIPPET_CHARACTERS] + "…"
    return f"[{rank}] {result.get('title', 'Untitled')}, {result['url']} ({published})\n{snippet}"

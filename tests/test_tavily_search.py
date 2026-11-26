import os

import pytest
import requests
from tavily import TavilyClient
from tavily.errors import UsageLimitExceededError

from tools.tavily_search import TavilySearch, tavily_client_from_environment

MICROSOFT_RESULT = {
    "title": "Microsoft gross margin 2026",
    "url": "https://example.com/msft-margin",
    "content": "Microsoft's gross margin for fiscal 2026 was 68.8%.",
    "score": 0.9,
    "published_date": "2026-07-29",
}


class FakeTavilyClient:
    def __init__(self, response: dict | None = None, error: Exception | None = None):
        self.response = response if response is not None else {"results": [MICROSOFT_RESULT]}
        self.error = error
        self.calls: list[dict] = []

    def search(self, **arguments) -> dict:
        self.calls.append(arguments)
        if self.error:
            raise self.error
        return self.response


def test_results_are_numbered_with_title_url_and_date():
    result = TavilySearch(FakeTavilyClient()).run({"query": "Microsoft gross margin"})

    assert not result.is_error
    assert result.content == (
        "[1] Microsoft gross margin 2026, https://example.com/msft-margin (published 2026-07-29)\n"
        "Microsoft's gross margin for fiscal 2026 was 68.8%."
    )


def test_search_uses_basic_depth_and_five_results_to_stay_in_the_free_tier():
    client = FakeTavilyClient()

    TavilySearch(client).run({"query": "Microsoft gross margin"})

    assert client.calls == [{"query": "Microsoft gross margin", "search_depth": "basic", "max_results": 5}]


def test_result_without_a_date_says_so():
    undated = {key: value for key, value in MICROSOFT_RESULT.items() if key != "published_date"}

    result = TavilySearch(FakeTavilyClient({"results": [undated]})).run({"query": "q"})

    assert "(date not given)" in result.content


def test_long_snippets_are_shortened():
    long_result = dict(MICROSOFT_RESULT, content="x" * 5000)

    result = TavilySearch(FakeTavilyClient({"results": [long_result]})).run({"query": "q"})

    assert len(result.content) < 2000
    assert result.content.endswith("…")


def test_no_results_is_a_finding_not_an_error():
    result = TavilySearch(FakeTavilyClient({"results": []})).run({"query": "q"})

    assert not result.is_error
    assert "No web results" in result.content


@pytest.mark.parametrize(
    "error",
    [UsageLimitExceededError("monthly limit"), requests.exceptions.ConnectionError("offline")],
)
def test_api_and_network_failures_become_error_results(error):
    result = TavilySearch(FakeTavilyClient(error=error)).run({"query": "q"})

    assert result.is_error
    assert "Web search failed" in result.content


def test_without_an_api_key_the_tool_says_web_search_is_unavailable(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    result = TavilySearch(tavily_client_from_environment()).run({"query": "q"})

    assert result.is_error
    assert "TAVILY_API_KEY" in result.content


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("TAVILY_API_KEY"), reason="needs TAVILY_API_KEY")
def test_live_search_returns_cited_results():
    result = TavilySearch(TavilyClient(api_key=os.environ["TAVILY_API_KEY"])).run({"query": "Microsoft gross margin"})

    assert not result.is_error
    assert result.content.startswith("[1] ")
    assert "https://" in result.content

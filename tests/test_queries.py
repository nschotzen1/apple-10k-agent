"""The assignment's two required queries, plus one the filing can only half
answer, run for real and checked against tests/ground_truth.md.

They call the Claude and Tavily APIs (about $0.45 per run) and need Qdrant
running with the filing indexed, so they run only when asked:

    pytest -m live tests/test_queries.py
"""

import re

import pytest

from agent import Answer
from config import load_settings
from main import TRACE_DIRECTORY, build_agent
from monitoring.trace_log import TraceLog

pytestmark = pytest.mark.live

QUERY_1 = (
    "What are Apple's top 3 risk factors mentioned in their latest 10-K, "
    "and what percentage of total revenue did they spend on R&D?"
)
QUERY_2 = (
    "How does Apple's gross margin compare to Microsoft's current gross margin, "
    "and what reasons does Apple cite in their 10-K for any margin pressure?"
)

# Half of it is in the 10-K (iPhone revenue), half is not (units sold): the
# assignment's "handle cases where information isn't available".
QUERY_3 = "How many iPhones did Apple sell in fiscal 2026, and how much revenue did they bring in?"
NOT_IN_THE_FILING = [
    "doesn't say", "does not say", "doesn't disclose", "does not disclose", "doesn't report",
    "does not report", "doesn't give", "does not give", "no unit", "not in the 10-k",
]


@pytest.fixture(scope="module")
def agent():
    # API keys come from .env, loaded by tests/conftest.py. Traced like CLI
    # runs, so a failing answer can be inspected in logs/traces/.
    return build_agent(load_settings(), listeners=[TraceLog(TRACE_DIRECTORY)])


def tool_names(answer: Answer) -> set[str]:
    return {call.name for call in answer.tool_calls}


def test_query_1_risk_factors_and_rd_share(agent):
    answer = agent.answer(QUERY_1)
    text = answer.text.lower()

    # Ground truth: R&D $45,765M / net sales $478,834M = 9.56% (Apple rounds to 10%),
    # from the income statement (Item 8, p. 32).
    assert "45,765" in answer.text
    assert "478,834" in answer.text
    assert "9.56" in answer.text
    assert "p. 32" in answer.text
    # The first three risk factors in filing order (pp. 6-7).
    assert "economic conditions" in text
    assert "politic" in text  # political, politics, geopolitics, ...
    assert "compet" in text
    assert "p. 6" in answer.text
    # Both readings of "top 3": says the filing does not rank them, then gives
    # a separately labelled view of its own. The wording varies between runs.
    assert "rank" in text
    assert any(label in text for label in ["my own", "judgment", "judgement", "my view"])
    assert "calculator" in tool_names(answer)
    assert "tavily_search" not in tool_names(answer)


def test_query_2_gross_margin_comparison_and_reasons(agent):
    answer = agent.answer(QUERY_2)
    text = answer.text.lower()

    # Ground truth: Apple FY2026 gross margin 48.8%, Products 39.3%, Services 76.2% (p. 27).
    assert "48.8" in answer.text
    assert "p. 27" in answer.text
    # Microsoft's figure, its period and its source (Microsoft's margin is in the 60s).
    assert re.search(r"microsoft[^.]*\b6\d(\.\d+)?\s?%", text)
    assert "fiscal" in text and "june" in text
    assert "https://" in answer.text
    # A comparison, and the premise corrected: Apple's margin rose.
    assert "point" in text
    assert "rose" in text or "increase" in text
    # At least one reason Apple gives for margin pressure.
    assert any(reason in text for reason in ["memory", "tariff", "downward pressure", "component"])
    assert "tavily_search" in tool_names(answer)


def test_query_3_says_what_the_filing_does_not_contain(agent):
    answer = agent.answer(QUERY_3)
    # Without markdown emphasis: "does **not** say" must match "does not say".
    text = answer.text.replace("*", "").lower()

    # The part that is there: iPhone net sales $254,098M (p. 26).
    assert "254,098" in answer.text
    # The part that is not: says the 10-K gives no unit count, instead of inventing one.
    # The wording varies between runs.
    assert any(phrase in text for phrase in NOT_IN_THE_FILING)

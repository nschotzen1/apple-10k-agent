"""The assignment's two required queries, run for real and checked against
tests/ground_truth.md.

They call the Claude and Tavily APIs (about $0.25 per run) and need Qdrant
running with the filing indexed, so they run only when asked:

    pytest -m live tests/test_queries.py
"""

import pytest
from dotenv import load_dotenv

from agent import Answer
from config import load_settings
from main import PROJECT_ROOT, build_agent

pytestmark = pytest.mark.live

QUERY_1 = (
    "What are Apple's top 3 risk factors mentioned in their latest 10-K, "
    "and what percentage of total revenue did they spend on R&D?"
)
QUERY_2 = (
    "How does Apple's gross margin compare to Microsoft's current gross margin, "
    "and what reasons does Apple cite in their 10-K for any margin pressure?"
)


@pytest.fixture(scope="module")
def agent():
    load_dotenv(PROJECT_ROOT / ".env")
    return build_agent(load_settings(), listeners=[])


def tool_names(answer: Answer) -> set[str]:
    return {call.name for call in answer.tool_calls}


def test_query_1_risk_factors_and_rd_share(agent):
    answer = agent.answer(QUERY_1)

    # Ground truth: R&D $45,765M / net sales $478,834M = 9.56% (Apple rounds to 10%).
    assert "45,765" in answer.text
    assert "478,834" in answer.text
    assert "9.56" in answer.text
    # The first three risk factors in filing order, p. 6-7.
    assert "economic conditions" in answer.text
    assert "compet" in answer.text.lower()
    assert "p. 6" in answer.text
    assert "calculator" in tool_names(answer)
    assert "tavily_search" not in tool_names(answer)


def test_query_2_gross_margin_comparison_and_reasons(agent):
    answer = agent.answer(QUERY_2)

    # Ground truth: Apple FY2026 gross margin 48.8%, Products 39.3%, Services 76.2% (p. 27).
    assert "48.8" in answer.text
    assert "p. 27" in answer.text
    assert "Microsoft" in answer.text
    assert "https://" in answer.text
    # The margin rose; the answer must not accept the question's "pressure" premise.
    assert "rose" in answer.text.lower() or "increase" in answer.text.lower()
    assert {"tavily_search", "read_10k_subsection"} <= tool_names(answer) or {"tavily_search", "search_10k"} <= tool_names(answer)

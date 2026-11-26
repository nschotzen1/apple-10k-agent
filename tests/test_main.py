from datetime import date

from agent_events import AnswerGiven, ModelCalled, QuestionAsked, ToolCalled
from llm_clients.llm_client import TokenUsage
from main import describe_event, load_system_prompt

USAGE = TokenUsage(input_tokens=12_000, output_tokens=800, cache_read_input_tokens=30_000, cache_creation_input_tokens=0)


def test_plan_text_beside_tool_calls_is_shown():
    event = ModelCalled(1, "claude-opus-5-5", "tool_use", USAGE, 0.05, 3.2, "req_1", "To answer this, I will: 1) ...")

    assert describe_event(event) == "[Agent] To answer this, I will: 1) ..."


def test_final_model_reply_is_not_repeated_because_the_answer_is_printed():
    event = ModelCalled(2, "claude-opus-5-5", "finished", USAGE, 0.05, 3.2, "req_2", "The answer.")

    assert describe_event(event) is None


def test_tool_call_shows_name_and_input_like_the_assignment_example():
    event = ToolCalled("search_10k", {"query": "R&D expense", "item": "8"}, 0.4, False, 2900, "...")

    assert describe_event(event) == '[Tool: search_10k - query="R&D expense", item="8"]'


def test_failed_tool_call_says_why():
    event = ToolCalled("tavily_search", {"query": "MSFT"}, 0.4, True, 40, "Web search failed (TimeoutError: 60).")

    assert describe_event(event) == '[Tool: tavily_search - query="MSFT"] failed: Web search failed (TimeoutError: 60).'


def test_answer_event_shows_the_answer_then_cost_and_tokens():
    event = AnswerGiven("Two.", 0.1234, USAGE)

    assert describe_event(event) == "\nTwo.\n\n[Cost $0.12 | input 12,000 + cached 30,000 tokens | output 800 tokens]"


def test_question_event_prints_nothing():
    assert describe_event(QuestionAsked("abc", "q")) is None


def test_system_prompt_is_read_from_its_file_with_todays_date():
    prompt = load_system_prompt(date(2026, 11, 26))

    assert "Today is 2026-11-26." in prompt
    assert "{today}" not in prompt

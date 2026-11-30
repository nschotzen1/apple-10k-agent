from dataclasses import replace
from datetime import date

import pytest

import main as cli
from agent_events import AnswerGiven, ModelCalled, QuestionAsked, ToolCalled
from config import load_settings
from llm_clients.llm_client import TokenUsage
from main import describe_event, load_system_prompt

USAGE = TokenUsage(input_tokens=12_000, output_tokens=800, cache_read_input_tokens=30_000, cache_creation_input_tokens=0)


def test_plan_text_beside_tool_calls_is_shown():
    event = ModelCalled(1, "claude-opus-5-5", "tool_use", USAGE, 0.05, 3.2, "req_1", "To answer this, I will: 1) ...")

    assert describe_event(event) == "[Agent] To answer this, I will: 1) ..."


def test_final_model_reply_is_not_repeated_because_the_answer_is_printed():
    event = ModelCalled(2, "claude-opus-5-5", "finished", USAGE, 0.05, 3.2, "req_2", "The answer.")

    assert describe_event(event) is None


def tool_line(name: str, tool_input: dict, is_error: bool = False, result: str = "...") -> str | None:
    return describe_event(ToolCalled(name, tool_input, 0.4, is_error, result))


# Tool lines read like the assignment's "[Tool: Document QA - Searching Risk
# Factors section]"; exact arguments stay in the trace.


def test_search_in_one_item_names_its_section():
    line = tool_line("search_10k", {"query": "supply chain", "item": "1A"})

    assert line == '[Tool: Document QA - Searching Risk Factors section for "supply chain"]'


def test_search_without_an_item_searches_the_whole_10k():
    assert tool_line("search_10k", {"query": "R&D"}) == '[Tool: Document QA - Searching the 10-K for "R&D"]'


def test_listing_subsections_names_the_section():
    assert tool_line("list_10k_subsections", {"item": "item 7"}) == "[Tool: Document QA - Listing the topics in MD&A]"


def test_reading_a_subsection_names_section_and_title():
    line = tool_line("read_10k_subsection", {"item": "8", "subsection": "CONSOLIDATED STATEMENTS OF OPERATIONS"})

    assert line == "[Tool: Document QA - Reading Financial Statements > CONSOLIDATED STATEMENTS OF OPERATIONS]"


def test_item_without_a_known_name_is_shown_by_number():
    assert tool_line("list_10k_subsections", {"item": "99"}) == "[Tool: Document QA - Listing the topics in Item 99]"


def test_web_search_and_calculator_lines():
    assert tool_line("tavily_search", {"query": "MSFT gross margin"}) == '[Tool: Web Search - "MSFT gross margin"]'
    assert tool_line("calculator", {"expression": "45765 / 478834 * 100"}) == "[Tool: Calculator - 45765 / 478834 * 100]"


def test_unknown_tool_or_unexpected_input_falls_back_to_name_and_arguments():
    assert tool_line("new_tool", {"x": 1}) == "[Tool: new_tool - x=1]"
    assert tool_line("search_10k", {"text": "R&D"}) == '[Tool: search_10k - text="R&D"]'


def test_failed_tool_call_says_why():
    line = tool_line("tavily_search", {"query": "MSFT"}, is_error=True, result="Web search failed (TimeoutError: 60).")

    assert line == '[Tool: Web Search - "MSFT"] failed: Web search failed (TimeoutError: 60).'


def test_answer_event_shows_the_answer_then_cost_and_tokens():
    event = AnswerGiven("Two.", 0.1234, USAGE)

    assert describe_event(event) == "\nTwo.\n\n[Cost $0.12 | input 12,000 + cached 30,000 tokens | output 800 tokens]"


def test_question_event_prints_nothing():
    assert describe_event(QuestionAsked("abc", "q")) is None


def test_system_prompt_is_read_from_its_file_with_todays_date():
    prompt = load_system_prompt(date(2026, 11, 26))

    assert "Today is 2026-11-26." in prompt
    assert "{today}" not in prompt


def test_help_prints_usage_without_asking_the_model(monkeypatch, capsys):
    def no_agent(*arguments, **keywords):
        raise AssertionError("--help must not build the agent (it would connect and spend money)")

    monkeypatch.setattr(cli, "build_agent", no_agent)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])

    assert exit_info.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_words_after_the_command_are_one_question(monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr(cli, "build_agent", lambda settings, listeners: object())
    monkeypatch.setattr(cli, "ask", lambda agent, question, trace_log: asked.append(question))

    cli.main(["What", "is", "R&D?"])

    assert asked == ["What is R&D?"]


class AnsweringAgent:
    def answer(self, question):
        return "an answer"


def test_answer_is_kept_when_no_trace_could_be_written(capsys, tmp_path):
    trace_log = cli.TraceLog(tmp_path)  # no question reached it, so no file

    cli.ask(AnsweringAgent(), "What is R&D?", trace_log)

    assert "[Trace: not written" in capsys.readouterr().out


def test_item_sent_as_a_number_still_names_its_section():
    assert tool_line("list_10k_subsections", {"item": 8}) == "[Tool: Document QA - Listing the topics in Financial Statements]"


def test_unknown_tool_in_config_is_a_setup_problem_not_a_traceback(monkeypatch):
    class ReadyClient:
        def __init__(self, *arguments, **keywords):
            pass

        def check_model_supports_effort(self):
            pass

    settings = load_settings()
    settings = replace(settings, tools=replace(settings.tools, enabled=["search_10k", "serch_web"]))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(cli, "_connect_vector_store", lambda settings: None)
    monkeypatch.setattr(cli, "AnthropicClient", ReadyClient)
    monkeypatch.setattr(cli, "anthropic_sdk_client", lambda: None)

    with pytest.raises(cli.SetupError, match="serch_web"):
        cli.build_agent(settings, listeners=[])

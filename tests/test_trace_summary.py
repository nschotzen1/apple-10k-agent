import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config import load_settings
from monitoring.trace_summary import describe_setup, question_timeline, read_trace, summarize_question, summarize_traces

START = datetime(2026, 11, 26, 21, 0, 0, tzinfo=timezone.utc)
USAGE = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 50}


def at(seconds: float) -> str:
    return (START + timedelta(seconds=seconds)).isoformat()


def question(seconds: float = 0, question_id: str = "q1") -> dict:
    return {"event": "QuestionAsked", "time": at(seconds), "question_id": question_id, "question": "R&D share?"}


def model_call(seconds: float, cost: float, duration: float, round_number: int = 1) -> dict:
    return {
        "event": "ModelCalled", "time": at(seconds), "round_number": round_number, "model": "claude-opus-5-5",
        "stop_reason": "tool_use", "usage": USAGE, "cost_usd": cost, "seconds": duration,
        "request_id": "req_1", "text": "To answer this, I will: 1) ...",
    }


def tool_call(seconds: float, name: str, duration: float, is_error: bool = False) -> dict:
    return {
        "event": "ToolCalled", "time": at(seconds), "name": name, "input": {"query": "R&D"},
        "seconds": duration, "is_error": is_error, "result": "full result text",
    }


def answer(seconds: float, cost: float) -> dict:
    return {"event": "AnswerGiven", "time": at(seconds), "text": "9.56%", "total_cost_usd": cost, "total_usage": USAGE}


ANSWERED = [
    question(0),
    model_call(3, cost=0.01, duration=3.0),
    tool_call(3.5, "search_10k", 0.5),
    tool_call(4, "calculator", 0.1),
    model_call(10, cost=0.02, duration=5.0, round_number=2),
    answer(10, cost=0.03),
]


def write_trace(directory: Path, name: str, events: list[dict]) -> None:
    (directory / name).write_text("".join(json.dumps(event) + "\n" for event in events))


# --- Reading a trace ---


def test_half_written_last_line_is_skipped(tmp_path):
    # The agent may be writing the line while the page reads the file.
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(question()) + "\n" + '{"event": "ModelCal')

    assert read_trace(path) == [question()]


# --- One question ---


def test_answered_question_has_its_cost_tokens_and_latency_breakdown():
    summary = summarize_question(ANSWERED, now=START + timedelta(hours=1))

    assert summary["status"] == "answered"
    assert summary["question"] == "R&D share?"
    assert summary["cost_usd"] == 0.03
    assert summary["total_seconds"] == 10.0
    assert summary["model_seconds"] == 8.0
    assert summary["tool_seconds"] == 0.6
    # Time neither in a model call nor in a tool: loading, network set-up.
    assert round(summary["other_seconds"], 6) == 1.4
    assert summary["model_rounds"] == 2
    assert summary["tokens"] == {"input": 200, "output": 40, "cache_read": 2000, "cache_write": 100}


def test_tools_are_broken_down_by_name():
    events = ANSWERED[:4] + [tool_call(4.5, "search_10k", 0.3, is_error=True)] + ANSWERED[4:]

    summary = summarize_question(events, now=START + timedelta(hours=1))

    assert summary["tools"] == {
        "search_10k": {"calls": 2, "seconds": 0.8, "errors": 1},
        "calculator": {"calls": 1, "seconds": 0.1, "errors": 0},
    }


def test_question_without_an_answer_is_running_while_events_are_recent():
    events = ANSWERED[:3]

    assert summarize_question(events, now=START + timedelta(seconds=20))["status"] == "running"


def test_question_without_an_answer_or_recent_events_is_unfinished():
    # The CLI was stopped mid-question; it will never answer.
    events = ANSWERED[:3]

    assert summarize_question(events, now=START + timedelta(hours=1))["status"] == "unfinished"


def test_running_cost_is_the_sum_of_model_calls_so_far():
    assert summarize_question(ANSWERED[:5], now=START + timedelta(seconds=20))["cost_usd"] == 0.03


def test_failed_model_call_marks_the_question_failed():
    failed = {"event": "ModelCallFailed", "time": at(5), "round_number": 2, "error": "overloaded", "seconds": 1.0}

    summary = summarize_question(ANSWERED[:3] + [failed], now=START + timedelta(seconds=6))

    assert summary["status"] == "failed"
    assert summary["model_seconds"] == 4.0  # the failed call's time counts too


def test_timeline_gives_each_event_its_offset_from_the_question():
    timeline = question_timeline(ANSWERED)

    assert [item["offset_seconds"] for item in timeline] == [0, 3, 3.5, 4, 10, 10]
    assert timeline[2]["result"] == "full result text"


# --- All questions ---


def test_questions_come_newest_first_with_totals(tmp_path):
    write_trace(tmp_path, "20261126-210000_q1.jsonl", ANSWERED)
    later = [{**event, "time": at(100 + index)} for index, event in enumerate(ANSWERED)]
    write_trace(tmp_path, "20261126-210140_q2.jsonl", [{**later[0], "question_id": "q2"}] + later[1:])

    overview = summarize_traces(tmp_path, now=START + timedelta(hours=1))

    assert [item["id"] for item in overview["questions"]] == ["20261126-210140_q2", "20261126-210000_q1"]
    assert overview["totals"]["questions"] == 2
    assert overview["totals"]["cost_usd"] == 0.06
    assert overview["totals"]["tools"]["search_10k"] == {"calls": 2, "seconds": 1.0, "errors": 0}


def test_empty_or_missing_folder_has_no_questions(tmp_path):
    overview = summarize_traces(tmp_path / "missing", now=START)

    assert overview["questions"] == []
    assert overview["totals"]["cost_usd"] == 0


# --- Setup ---


def test_setup_names_models_apis_and_tools_and_whether_keys_are_set():
    setup = describe_setup(load_settings(), {"ANTHROPIC_API_KEY": "sk-ant-secret", "TAVILY_API_KEY": ""})

    assert setup["agent"]["model"] == "claude-opus-5-5"
    assert setup["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert setup["tools"][0] == "search_10k"
    assert [(api["name"], api["key_set"]) for api in setup["apis"]] == [
        ("Anthropic", True),
        ("Tavily", False),
    ]


def test_setup_never_contains_a_key_value():
    setup = describe_setup(load_settings(), {"ANTHROPIC_API_KEY": "sk-ant-secret", "TAVILY_API_KEY": "tvly-secret"})

    assert "secret" not in json.dumps(setup)

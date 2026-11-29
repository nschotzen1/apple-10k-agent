"""Turn the trace files into what the monitoring page shows.

Reads only what the agent already writes (logs/traces/*.jsonl, one file
per question, see trace_log.py) and config.toml, so the page needs no
change to the agent. Plain dicts in and out, ready to send as JSON.
"""

import json
from datetime import datetime
from pathlib import Path

from config import Settings

# Shown on the page so a reviewer sees which services the agent calls.
# Only whether each key is set is reported, never its value.
APIS = [
    {"name": "Anthropic", "purpose": "the agent's model", "key_variable": "ANTHROPIC_API_KEY"},
    {"name": "Tavily", "purpose": "web search", "key_variable": "TAVILY_API_KEY"},
]

# A question with no answer whose last event is older than this has
# stopped (the CLI was closed). A model reply rarely takes over a minute,
# so three minutes leaves room without leaving dead runs "running".
RUNNING_WINDOW_SECONDS = 180

# Rounding for the page: milliseconds and hundredths of a cent are the
# finest anyone reads, and rounding hides float noise like 0.6000000001.
SECONDS_DIGITS = 3
COST_DIGITS = 6


def describe_setup(settings: Settings, environment: dict[str, str]) -> dict:
    return {
        "agent": {
            "model": settings.agent.model,
            "effort": settings.agent.effort,
            "max_tool_rounds": settings.agent.max_tool_rounds,
            "max_cost_per_question_usd": settings.agent.max_cost_per_question_usd,
        },
        "embedding_model": settings.embedding.model,
        "qdrant_url": settings.vector_db.qdrant_url,
        "tools": settings.tools.enabled,
        "apis": [
            {"name": api["name"], "purpose": api["purpose"], "key_set": bool(environment.get(api["key_variable"]))}
            for api in APIS
        ],
    }


def read_trace(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            # The agent may be halfway through writing this line; the next
            # refresh reads it whole.
            continue
    return events


def summarize_traces(trace_directory: Path, now: datetime) -> dict:
    """Every question, newest first, with totals across all of them."""
    # File names start with the time, so name order is time order.
    paths = sorted(trace_directory.glob("*.jsonl"), reverse=True) if trace_directory.is_dir() else []
    questions = []
    for path in paths:
        events = read_trace(path)
        if events:
            questions.append({"id": path.stem, **summarize_question(events, now)})
    return {"questions": questions, "totals": _totals(questions)}


def summarize_question(events: list[dict], now: datetime) -> dict:
    # Failed attempts took time too, but only completed calls have tokens and cost.
    model_attempts = [event for event in events if event["event"] in ("ModelCalled", "ModelCallFailed")]
    model_calls = [event for event in events if event["event"] == "ModelCalled"]
    tool_events = [event for event in events if event["event"] == "ToolCalled"]
    answers = [event for event in events if event["event"] == "AnswerGiven"]

    started, last_event = _time(events[0]), _time(events[-1])
    total_seconds = (last_event - started).total_seconds()
    model_seconds = sum(event["seconds"] for event in model_attempts)
    tool_seconds = sum(event["seconds"] for event in tool_events)
    # While running there is no total yet; the model calls so far are the cost.
    cost = answers[0]["total_cost_usd"] if answers else sum(event["cost_usd"] for event in model_calls)
    return {
        "question": next((event["question"] for event in events if event["event"] == "QuestionAsked"), ""),
        "started": events[0]["time"],
        "status": _status(events, answers, last_event, now),
        "cost_usd": round(cost, COST_DIGITS),
        "total_seconds": round(total_seconds, SECONDS_DIGITS),
        "model_seconds": round(model_seconds, SECONDS_DIGITS),
        "tool_seconds": round(tool_seconds, SECONDS_DIGITS),
        # Time in neither a model call nor a tool: the agent's own work
        # between calls, such as building the next request. Floored at 0
        # because durations and event times are measured by separate clocks.
        "other_seconds": round(max(total_seconds - model_seconds - tool_seconds, 0), SECONDS_DIGITS),
        "model_rounds": len(model_calls),
        "tokens": _tokens(model_calls),
        "tools": _tools_by_name(tool_events),
    }


def question_timeline(events: list[dict]) -> list[dict]:
    """Each event as written, plus its seconds since the question was asked."""
    started = _time(events[0])
    return [
        {**event, "offset_seconds": round((_time(event) - started).total_seconds(), SECONDS_DIGITS)} for event in events
    ]


def _status(events: list[dict], answers: list[dict], last_event: datetime, now: datetime) -> str:
    if answers:
        return "answered"
    if events[-1]["event"] == "ModelCallFailed":
        return "failed"
    if (now - last_event).total_seconds() < RUNNING_WINDOW_SECONDS:
        return "running"
    return "unfinished"


def _tokens(calls: list[dict]) -> dict:
    return {
        "input": sum(call["usage"]["input_tokens"] for call in calls),
        "output": sum(call["usage"]["output_tokens"] for call in calls),
        "cache_read": sum(call["usage"]["cache_read_input_tokens"] for call in calls),
        "cache_write": sum(call["usage"]["cache_creation_input_tokens"] for call in calls),
    }


def _tools_by_name(tool_events: list[dict]) -> dict:
    tools: dict[str, dict] = {}
    for event in tool_events:
        _add_to_tally(tools, event["name"], calls=1, seconds=event["seconds"], errors=int(event["is_error"]))
    return tools


def _totals(questions: list[dict]) -> dict:
    tools: dict[str, dict] = {}
    for summary in questions:
        for name, tool in summary["tools"].items():
            _add_to_tally(tools, name, tool["calls"], tool["seconds"], tool["errors"])
    return {
        "questions": len(questions),
        "cost_usd": round(sum(summary["cost_usd"] for summary in questions), COST_DIGITS),
        "model_seconds": round(sum(summary["model_seconds"] for summary in questions), SECONDS_DIGITS),
        "tool_seconds": round(sum(summary["tool_seconds"] for summary in questions), SECONDS_DIGITS),
        "tools": tools,
    }


def _add_to_tally(tools: dict[str, dict], name: str, calls: int, seconds: float, errors: int) -> None:
    # A plain dict keeps first-use order, so tools are listed in the order
    # the agent first used them.
    tool = tools.setdefault(name, {"calls": 0, "seconds": 0.0, "errors": 0})
    tool["calls"] += calls
    tool["seconds"] = round(tool["seconds"] + seconds, SECONDS_DIGITS)
    tool["errors"] += errors


def _time(event: dict) -> datetime:
    return datetime.fromisoformat(event["time"])

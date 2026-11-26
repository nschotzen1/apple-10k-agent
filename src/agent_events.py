"""What the agent reports while it works, for the CLI and the trace file.

The agent calls each listener with every event; a listener is any function
taking one event. Plain data, so a trace file or a future web UI can use
the same events.
"""

from collections.abc import Callable
from dataclasses import dataclass

from llm_clients.llm_client import TokenUsage


@dataclass(frozen=True)
class QuestionAsked:
    question_id: str
    question: str


@dataclass(frozen=True)
class ModelCalled:
    round_number: int
    model: str
    stop_reason: str
    usage: TokenUsage
    cost_usd: float
    seconds: float
    request_id: str | None
    # The model's own words alongside its tool calls, e.g. its plan.
    text: str


@dataclass(frozen=True)
class ModelCallFailed:
    round_number: int
    error: str
    seconds: float


@dataclass(frozen=True)
class ToolCalled:
    name: str
    input: dict
    seconds: float
    is_error: bool
    # The full text the model read: the trace must show the evidence behind
    # every citation, not just its start.
    result: str


@dataclass(frozen=True)
class AnswerGiven:
    text: str
    total_cost_usd: float
    total_usage: TokenUsage


AgentEvent = QuestionAsked | ModelCalled | ModelCallFailed | ToolCalled | AnswerGiven
EventListener = Callable[[AgentEvent], None]

"""What the agent reports while it works, for the CLI and the trace file.

The agent calls each listener with every event; a listener is any function
taking one event. Plain data, so a trace file or a future web UI can use
the same events.
"""

from collections.abc import Callable
from dataclasses import dataclass

from llm_clients.llm_client import TokenUsage

# A tool result is often thousands of characters; the event keeps the start,
# enough to see what came back. The full text stays in the conversation.
RESULT_PREVIEW_CHARACTERS = 300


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
class ToolCalled:
    name: str
    input: dict
    seconds: float
    is_error: bool
    result_characters: int
    result_preview: str


@dataclass(frozen=True)
class AnswerGiven:
    text: str
    total_cost_usd: float
    total_usage: TokenUsage


AgentEvent = QuestionAsked | ModelCalled | ToolCalled | AnswerGiven
EventListener = Callable[[AgentEvent], None]

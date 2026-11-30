"""The chat-model interface the agent uses, independent of any provider.

The agent keeps the conversation as neutral items (UserMessage, LLMResponse,
ToolResultsMessage); each provider's client turns them into its own request
format. A model's earlier reply must go back exactly as it came (Claude
checks its reasoning blocks), so LLMResponse carries the provider's own
reply as an opaque `provider_reply` that only that client reads.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from tools.tool import Tool, ToolResult


class LLMUnavailableError(Exception):
    """The model could not be reached or returned an API error."""


class StopReason(Enum):
    FINISHED = "finished"
    TOOL_USE = "tool_use"
    # The reply hit max_tokens and was cut off.
    OUTPUT_LIMIT = "output_limit"
    # The model's safety checks declined the request.
    REFUSED = "refused"
    OTHER = "other"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    # Input served from the prompt cache (cheap) and written to it (slightly dearer).
    cache_read_input_tokens: int
    cache_creation_input_tokens: int


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    usage: TokenUsage
    # The model that answered; differs from the requested one after a refusal fallback.
    model: str
    # The provider's id for this call, for support requests and the trace.
    request_id: str | None
    provider_reply: object


@dataclass(frozen=True)
class ToolResultsMessage:
    # (tool call id, result) for every call in the previous reply, in order.
    results: list[tuple[str, ToolResult]]
    # Text for the model after the results, e.g. that a limit was reached.
    note: str = ""


ConversationItem = UserMessage | LLMResponse | ToolResultsMessage


class LLMClient(Protocol):
    model: str

    def respond(self, system_prompt: str, conversation: list[ConversationItem], tools: list[Tool]) -> LLMResponse:
        """The model's next reply to the conversation. Raises LLMUnavailableError."""

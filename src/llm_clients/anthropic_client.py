"""The LLMClient for Claude. The only module that imports anthropic.

Uses the Messages API with our own tool loop (agent.py), not the SDK's beta
tool runner: the loop is what this project is graded on, and every step of
it stays visible.
"""

import anthropic

from llm_clients.llm_client import (
    ConversationItem,
    LLMResponse,
    LLMUnavailableError,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolResultsMessage,
    UserMessage,
)
from tools.tool import Tool

# One reply is a short answer or a few tool calls; 16,000 leaves room for
# the model's reasoning and stays under the SDK's non-streaming time limit.
MAX_OUTPUT_TOKENS = 16_000

# Server-side refusal fallback (beta): if the model declines, another model
# answers within the same call. "default" lets the API choose which model.
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"

STOP_REASONS = {
    "end_turn": StopReason.FINISHED,
    "tool_use": StopReason.TOOL_USE,
    "max_tokens": StopReason.OUTPUT_LIMIT,
    "refusal": StopReason.REFUSED,
}


class AnthropicClient:
    def __init__(self, sdk_client: anthropic.Anthropic, model: str, effort: str, refusal_fallback: bool):
        self._sdk_client = sdk_client
        self.model = model
        self._effort = effort
        # Not every model offers the fallback (Claude Haiku 5.5 does not).
        self._refusal_fallback = refusal_fallback

    def respond(self, system_prompt: str, conversation: list[ConversationItem], tools: list[Tool]) -> LLMResponse:
        fallback_arguments = {"betas": [REFUSAL_FALLBACK_BETA], "fallbacks": "default"} if self._refusal_fallback else {}
        try:
            reply = self._sdk_client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system_prompt,
                messages=[_to_message(item) for item in conversation],
                tools=[_to_tool_definition(tool) for tool in tools],
                output_config={"effort": self._effort},
                # Each loop round re-sends the prompt, tools and history;
                # cached input costs 5% of the normal price.
                cache_control={"type": "ephemeral"},
                **fallback_arguments,
            )
        except anthropic.APIError as error:
            raise LLMUnavailableError(f"Claude API error: {error}") from error
        return _to_response(reply)

    def check_model_supports_effort(self) -> None:
        """Fail at startup, not mid-question, if config.toml names an effort the model lacks."""
        # e.g. EffortCapability(low=CapabilitySupport(supported=True), ..., supported=True)
        try:
            effort_capability = self._sdk_client.models.retrieve(self.model).capabilities.effort
        except anthropic.APIError as error:
            raise LLMUnavailableError(f"Claude API error: {error}") from error
        supported = [
            level
            for level in type(effort_capability).model_fields
            if level != "supported" and getattr(effort_capability, level).supported
        ]
        if self._effort not in supported:
            raise ValueError(f"{self.model} does not support effort {self._effort!r}; supported: {supported}.")


def anthropic_sdk_client() -> anthropic.Anthropic:
    # Reads ANTHROPIC_API_KEY from the environment (.env, loaded by main.py).
    return anthropic.Anthropic()


def _to_tool_definition(tool: Tool) -> dict:
    # strict: the API guarantees the input matches the schema.
    return {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema, "strict": True}


def _to_message(item: ConversationItem) -> dict:
    if isinstance(item, UserMessage):
        return {"role": "user", "content": item.text}
    if isinstance(item, LLMResponse):
        # The whole earlier reply, unchanged: its reasoning blocks are checked.
        return {"role": "assistant", "content": item.provider_reply.content}
    if isinstance(item, ToolResultsMessage):
        # All results in one message: splitting them teaches the model to
        # stop calling tools in parallel.
        content = [
            {"type": "tool_result", "tool_use_id": call_id, "content": result.content, "is_error": result.is_error}
            for call_id, result in item.results
        ]
        if item.note:
            # Tool results must come first in the message; text may follow them.
            content.append({"type": "text", "text": item.note})
        return {"role": "user", "content": content}
    raise TypeError(f"Unknown conversation item: {item!r}")


def _to_response(reply) -> LLMResponse:
    usage = reply.usage
    return LLMResponse(
        text="".join(block.text for block in reply.content if block.type == "text"),
        tool_calls=[ToolCall(block.id, block.name, block.input) for block in reply.content if block.type == "tool_use"],
        stop_reason=STOP_REASONS.get(reply.stop_reason, StopReason.OTHER),
        usage=TokenUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens or 0,
            cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
        ),
        model=reply.model,
        request_id=reply._request_id,
        provider_reply=reply,
    )

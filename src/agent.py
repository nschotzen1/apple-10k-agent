"""The agent: answers a question by letting the model call tools in a loop.

1. Send the question, system prompt and tool list to the model.
2. If the reply asks for tools, run them all and send every result back in
   one message; repeat.
3. When the reply is a final answer, return it.

The loop also stops at max_tool_rounds or when the question has cost more
than max_cost_per_question_usd, and never crashes on a tool or API failure:
the model or the user is told what went wrong instead.
"""

import logging
import time
import uuid
from dataclasses import dataclass

from agent_events import (
    AgentEvent,
    AnswerGiven,
    EventListener,
    ModelCalled,
    ModelCallFailed,
    QuestionAsked,
    ToolCalled,
)
from config import AgentSettings
from cost import cost_usd
from llm_clients.llm_client import (
    ConversationItem,
    LLMClient,
    LLMResponse,
    LLMUnavailableError,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolResultsMessage,
    UserMessage,
)
from tools.tool import Tool, ToolResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Answer:
    text: str
    tool_calls: list[ToolCall]
    total_cost_usd: float
    total_usage: TokenUsage


class Agent:
    def __init__(
        self,
        llm_client: LLMClient,
        tools: list[Tool],
        system_prompt: str,
        settings: AgentSettings,
        listeners: list[EventListener],
    ):
        self._llm_client = llm_client
        self._tools = tools
        self._tools_by_name = {tool.name: tool for tool in tools}
        self._system_prompt = system_prompt
        self._settings = settings
        self._listeners = listeners

    def answer(self, question: str) -> Answer:
        self._emit(QuestionAsked(question_id=uuid.uuid4().hex[:8], question=question))
        conversation: list[ConversationItem] = [UserMessage(question)]
        tool_calls: list[ToolCall] = []
        total_cost = 0.0
        total_usage = TokenUsage(0, 0, 0, 0)

        for round_number in range(1, self._settings.max_tool_rounds + 1):
            started = time.monotonic()
            try:
                response = self._llm_client.respond(self._system_prompt, conversation, self._tools)
            except LLMUnavailableError as error:
                self._emit(ModelCallFailed(round_number, str(error), seconds=time.monotonic() - started))
                text = f"The model could not be reached ({error}). Please try again."
                return self._finish(text, tool_calls, total_cost, total_usage)
            call_cost = cost_usd(response.usage, self._prices_for(response.model))
            total_cost += call_cost
            total_usage = _add_usage(total_usage, response.usage)
            self._emit(
                ModelCalled(
                    round_number=round_number,
                    model=response.model,
                    stop_reason=response.stop_reason.value,
                    usage=response.usage,
                    cost_usd=call_cost,
                    seconds=time.monotonic() - started,
                    request_id=response.request_id,
                    text=response.text,
                )
            )
            conversation.append(response)

            if response.stop_reason != StopReason.TOOL_USE:
                return self._finish(_final_text(response), tool_calls, total_cost, total_usage)
            if round_number == self._settings.max_tool_rounds:
                # No model call is left to read these tools' results.
                break
            if total_cost >= self._settings.max_cost_per_question_usd:
                text = (
                    f"Stopped: this question has cost ${total_cost:.2f}, over the "
                    f"${self._settings.max_cost_per_question_usd:.2f} limit (config.toml [agent])."
                )
                return self._finish(text, tool_calls, total_cost, total_usage)
            tool_calls.extend(response.tool_calls)
            conversation.append(ToolResultsMessage([(call.id, self._run_tool(call)) for call in response.tool_calls]))

        text = f"Stopped after {self._settings.max_tool_rounds} model replies without a final answer (config.toml [agent])."
        return self._finish(text, tool_calls, total_cost, total_usage)

    def _run_tool(self, call: ToolCall) -> ToolResult:
        started = time.monotonic()
        tool = self._tools_by_name.get(call.name)
        if tool is None:
            result = ToolResult(f"No tool named {call.name!r}.", is_error=True)
        else:
            try:
                result = tool.run(call.input)
            except Exception as error:
                # Any tool bug becomes a result the model can work around;
                # the full traceback goes to the log for us.
                logger.exception("Tool %s crashed on %r", call.name, call.input)
                result = ToolResult(f"{call.name} failed: {type(error).__name__}: {error}", is_error=True)
        self._emit(
            ToolCalled(
                name=call.name,
                input=call.input,
                seconds=time.monotonic() - started,
                is_error=result.is_error,
                result=result.content,
            )
        )
        return result

    def _prices_for(self, model: str):
        # A refusal fallback may answer with a model we have no prices for;
        # estimate with the configured model's prices rather than fail.
        if model not in self._settings.prices:
            logger.warning("No prices for %s in config.toml; estimating cost with %s prices.", model, self._settings.model)
            return self._settings.prices[self._settings.model]
        return self._settings.prices[model]

    def _finish(self, text: str, tool_calls: list[ToolCall], total_cost: float, total_usage: TokenUsage) -> Answer:
        self._emit(AnswerGiven(text=text, total_cost_usd=total_cost, total_usage=total_usage))
        return Answer(text=text, tool_calls=tool_calls, total_cost_usd=total_cost, total_usage=total_usage)

    def _emit(self, event: AgentEvent) -> None:
        for listener in self._listeners:
            try:
                listener(event)
            except Exception:
                # Display and tracing are side jobs; a full disk or a broken
                # printer must not cost the user their answer.
                logger.exception("Event listener %r failed on %s", listener, type(event).__name__)


def _final_text(response: LLMResponse) -> str:
    if response.stop_reason == StopReason.REFUSED:
        return "The model declined to answer this question."
    if response.stop_reason == StopReason.OUTPUT_LIMIT:
        return f"{response.text}\n\n[The answer was cut off at the output limit.]"
    return response.text or "The model stopped without giving an answer."


def _add_usage(total: TokenUsage, more: TokenUsage) -> TokenUsage:
    return TokenUsage(
        input_tokens=total.input_tokens + more.input_tokens,
        output_tokens=total.output_tokens + more.output_tokens,
        cache_read_input_tokens=total.cache_read_input_tokens + more.cache_read_input_tokens,
        cache_creation_input_tokens=total.cache_creation_input_tokens + more.cache_creation_input_tokens,
    )

"""The agent: answers a question by letting the model call tools in a loop.

1. Send the question, system prompt and tool list to the model.
2. If the reply asks for tools, run them all and send every result back in
   one message; repeat.
3. When the reply is a final answer, return it.

At max_tool_rounds, or once the question has cost max_cost_per_question_usd,
the tools still asked for are not run: one closing call asks the model to
answer from what it has gathered and say what is missing. The loop never
crashes on a tool or API failure: the model or the user is told what went
wrong instead.
"""

import itertools
import logging
import time
import uuid
from dataclasses import dataclass, field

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


@dataclass
class _QuestionTotals:
    """What one question has used so far, added up across model calls."""

    tool_calls: list[ToolCall] = field(default_factory=list)
    cost_usd: float = 0.0
    usage: TokenUsage = field(default_factory=lambda: TokenUsage(0, 0, 0, 0))


CLOSING_NOTE = (
    "{limit} was reached, so no more tools can run. Answer now from what you "
    "have gathered, cite it as usual, and say what you could not check."
)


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
        totals = _QuestionTotals()

        # No end here: every round returns, at the latest when a limit is reached.
        for round_number in itertools.count(start=1):
            try:
                response = self._call_model(round_number, conversation, totals)
            except LLMUnavailableError as error:
                return self._finish(f"The model could not be reached ({error}). Please try again.", totals)
            if response.stop_reason != StopReason.TOOL_USE:
                return self._finish(_final_text(response), totals)
            limit = self._limit_reached(round_number, totals.cost_usd)
            if limit:
                return self._closing_answer(limit, round_number, response.tool_calls, conversation, totals)
            totals.tool_calls.extend(response.tool_calls)
            conversation.append(ToolResultsMessage([(call.id, self._run_tool(call)) for call in response.tool_calls]))

    def _call_model(self, round_number: int, conversation: list[ConversationItem], totals: _QuestionTotals) -> LLMResponse:
        """One model call: its cost is added to the totals and it joins the conversation."""
        started = time.monotonic()
        try:
            response = self._llm_client.respond(self._system_prompt, conversation, self._tools)
        except LLMUnavailableError as error:
            self._emit(ModelCallFailed(round_number, str(error), seconds=time.monotonic() - started))
            raise
        call_cost = cost_usd(response.usage, self._prices_for(response.model))
        totals.cost_usd += call_cost
        totals.usage = _add_usage(totals.usage, response.usage)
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
        return response

    def _limit_reached(self, round_number: int, cost_so_far: float) -> str | None:
        """Which limit stops the tools, in words, or None while both allow more."""
        # >=, not ==: a limit of 0 must stop too, not run until the cost limit.
        if round_number >= self._settings.max_tool_rounds:
            return f"The limit of {self._settings.max_tool_rounds} model replies"
        if cost_so_far >= self._settings.max_cost_per_question_usd:
            return f"The ${self._settings.max_cost_per_question_usd:.2f} cost limit"
        return None

    def _closing_answer(
        self,
        limit: str,
        round_number: int,
        unrun_calls: list[ToolCall],
        conversation: list[ConversationItem],
        totals: _QuestionTotals,
    ) -> Answer:
        """One more model call, asking for an answer from what was gathered.

        Every tool call needs a result before the model can reply, so each
        one is answered "not run". Tools stay declared: the API requires them
        once the conversation holds tool calls, and Claude Opus 5.5 does not
        accept a forced tool choice, so the instruction is in the note.
        """
        not_run = ToolResult(f"Not run: {limit.lower()} was reached.", is_error=True)
        conversation.append(ToolResultsMessage([(call.id, not_run) for call in unrun_calls], note=CLOSING_NOTE.format(limit=limit)))
        stopped = f"Stopped after {round_number} model replies without a final answer (config.toml [agent])."
        try:
            response = self._call_model(round_number + 1, conversation, totals)
        except LLMUnavailableError:
            return self._finish(stopped, totals)
        if response.stop_reason == StopReason.TOOL_USE:
            # It asked for tools again instead of answering: keep any text it wrote.
            text = f"{response.text}\n\n{stopped}" if response.text else stopped
            return self._finish(text, totals)
        explanation = f"[Stopped early: {limit.lower()} was reached; this answer uses what was gathered before then (config.toml [agent]).]"
        return self._finish(f"{_final_text(response)}\n\n{explanation}", totals)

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

    def _finish(self, text: str, totals: _QuestionTotals) -> Answer:
        self._emit(AnswerGiven(text=text, total_cost_usd=totals.cost_usd, total_usage=totals.usage))
        return Answer(text=text, tool_calls=totals.tool_calls, total_cost_usd=totals.cost_usd, total_usage=totals.usage)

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

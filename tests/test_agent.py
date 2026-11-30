from agent import Agent
from agent_events import AnswerGiven, ModelCalled, ModelCallFailed, QuestionAsked, ToolCalled
from config import AgentSettings, ModelPrices
from llm_clients.llm_client import (
    LLMResponse,
    LLMUnavailableError,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolResultsMessage,
    UserMessage,
)
from tools.calculator import Calculator
from tools.tool import ToolResult

MODEL = "claude-opus-5-5"
# 1 million output tokens = $20, so each scripted reply below costs $0.02.
SETTINGS = AgentSettings(
    model=MODEL,
    effort="high",
    refusal_fallback=True,
    max_cost_per_question_usd=0.50,
    max_tool_rounds=10,
    prices={MODEL: ModelPrices(input=4.0, output=20.0, cache_read=0.2, cache_write=5.0)},
)
USAGE = TokenUsage(input_tokens=0, output_tokens=1_000, cache_read_input_tokens=0, cache_creation_input_tokens=0)


def reply(text: str = "", tool_calls: list[ToolCall] | None = None, stop_reason: StopReason | None = None) -> LLMResponse:
    stop = stop_reason or (StopReason.TOOL_USE if tool_calls else StopReason.FINISHED)
    return LLMResponse(text, tool_calls or [], stop, USAGE, MODEL, request_id="req_1", provider_reply=None)


class ScriptedLLM:
    """Gives the scripted replies in order and keeps each conversation it was sent."""

    model = MODEL

    def __init__(self, replies: list[LLMResponse | Exception]):
        self.replies = replies
        self.conversations: list[list] = []

    def respond(self, system_prompt, conversation, tools):
        self.conversations.append(list(conversation))
        next_reply = self.replies.pop(0)
        if isinstance(next_reply, Exception):
            raise next_reply
        return next_reply


class BrokenTool:
    name = "broken"
    description = "Always crashes."
    input_schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}

    def run(self, tool_input: dict) -> ToolResult:
        raise RuntimeError("disk on fire")


def make_agent(llm: ScriptedLLM, settings: AgentSettings = SETTINGS, events: list | None = None) -> Agent:
    listeners = [events.append] if events is not None else []
    return Agent(llm, [Calculator(), BrokenTool()], "system prompt", settings, listeners)


CALCULATE = ToolCall("call_1", "calculator", {"expression": "45765 / 478834 * 100"})


def test_answer_without_tools_is_the_models_text():
    answer = make_agent(ScriptedLLM([reply("Apple has 28 risk factors.")])).answer("How many?")

    assert answer.text == "Apple has 28 risk factors."
    assert answer.tool_calls == []


def test_tool_results_go_back_to_the_model_until_it_answers():
    llm = ScriptedLLM([reply(tool_calls=[CALCULATE]), reply("R&D was 9.56% of net sales.")])

    answer = make_agent(llm).answer("R&D share?")

    second_conversation = llm.conversations[1]
    assert second_conversation[0] == UserMessage("R&D share?")
    assert second_conversation[2] == ToolResultsMessage([("call_1", ToolResult("45765 / 478834 * 100 = 9.557592"))])
    assert answer.text == "R&D was 9.56% of net sales."
    assert answer.tool_calls == [CALCULATE]


def test_several_tool_calls_in_one_reply_are_answered_in_one_message():
    second = ToolCall("call_2", "calculator", {"expression": "1 + 1"})
    llm = ScriptedLLM([reply(tool_calls=[CALCULATE, second]), reply("Done.")])

    make_agent(llm).answer("q")

    results = llm.conversations[1][2].results
    assert [call_id for call_id, _ in results] == ["call_1", "call_2"]


def test_a_crashing_tool_becomes_an_error_result_and_the_agent_carries_on():
    llm = ScriptedLLM([reply(tool_calls=[ToolCall("call_1", "broken", {})]), reply("The tool failed; no answer.")])

    answer = make_agent(llm).answer("q")

    [(_, result)] = llm.conversations[1][2].results
    assert result.is_error
    assert "broken failed: RuntimeError: disk on fire" in result.content
    assert answer.text == "The tool failed; no answer."


def test_unknown_tool_name_is_an_error_result():
    llm = ScriptedLLM([reply(tool_calls=[ToolCall("call_1", "teleport", {})]), reply("Sorry.")])

    make_agent(llm).answer("q")

    [(_, result)] = llm.conversations[1][2].results
    assert result.is_error
    assert "No tool named 'teleport'" in result.content


def test_model_unavailable_gives_a_clear_answer_instead_of_crashing():
    answer = make_agent(ScriptedLLM([LLMUnavailableError("Claude API error: overloaded")])).answer("q")

    assert answer.text == "The model could not be reached (Claude API error: overloaded). Please try again."


def test_at_the_round_limit_the_model_answers_from_what_it_has():
    # Throwing away everything gathered would leave the user with nothing.
    settings = AgentSettings(**{**SETTINGS.__dict__, "max_tool_rounds": 2})
    llm = ScriptedLLM([
        reply(tool_calls=[CALCULATE]),
        reply(tool_calls=[CALCULATE]),
        reply("R&D was 9.56%; I could not check the 2025 figure."),
    ])

    answer = make_agent(llm, settings).answer("q")

    # The tools asked for in the last round still run: they are nearly free,
    # and the closing call reads their results.
    closing_request = llm.conversations[2][-1]
    assert isinstance(closing_request, ToolResultsMessage)
    assert [result.content for _, result in closing_request.results] == ["45765 / 478834 * 100 = 9.557592"]
    assert "answer now" in closing_request.note.lower()
    assert answer.text.startswith("R&D was 9.56%; I could not check the 2025 figure.")
    assert "[Stopped early: the limit of 2 model replies was reached" in answer.text


def test_at_the_cost_limit_the_model_answers_from_what_it_has():
    settings = AgentSettings(**{**SETTINGS.__dict__, "max_cost_per_question_usd": 0.03})
    llm = ScriptedLLM([reply(tool_calls=[CALCULATE]), reply(tool_calls=[CALCULATE]), reply("Partial answer.")])

    answer = make_agent(llm, settings).answer("q")

    assert len(llm.conversations) == 3
    assert answer.text.startswith("Partial answer.")
    assert "the $0.03 cost limit was reached" in answer.text
    # The closing reply is paid for too, so the total can pass the limit by one reply.
    assert round(answer.total_cost_usd, 2) == 0.06


def test_if_the_model_still_asks_for_tools_the_user_is_told_it_stopped():
    settings = AgentSettings(**{**SETTINGS.__dict__, "max_tool_rounds": 2})
    llm = ScriptedLLM([reply(tool_calls=[CALCULATE])] * 3)

    answer = make_agent(llm, settings).answer("q")

    assert "Stopped after 2 model replies without a final answer" in answer.text


def test_refusal_and_cut_off_replies_are_explained():
    refused = make_agent(ScriptedLLM([reply(stop_reason=StopReason.REFUSED)])).answer("q")
    cut_off = make_agent(ScriptedLLM([reply("Partial", stop_reason=StopReason.OUTPUT_LIMIT)])).answer("q")

    assert refused.text == "The model declined to answer this question."
    assert cut_off.text == "Partial\n\n[The answer was cut off at the output limit.]"


def test_cost_and_tokens_are_totalled_over_all_calls():
    answer = make_agent(ScriptedLLM([reply(tool_calls=[CALCULATE]), reply("Done.")])).answer("q")

    assert answer.total_cost_usd == 0.04
    assert answer.total_usage.output_tokens == 2_000


def test_events_tell_the_whole_story_in_order():
    events: list = []

    make_agent(ScriptedLLM([reply(tool_calls=[CALCULATE]), reply("Done.")]), events=events).answer("R&D share?")

    assert [type(event) for event in events] == [QuestionAsked, ModelCalled, ToolCalled, ModelCalled, AnswerGiven]
    assert events[0].question == "R&D share?"
    assert (events[1].model, events[1].stop_reason, events[1].cost_usd, events[1].request_id) == (MODEL, "tool_use", 0.02, "req_1")
    assert (events[2].name, events[2].input, events[2].is_error) == ("calculator", CALCULATE.input, False)
    assert events[2].result == "45765 / 478834 * 100 = 9.557592"
    assert events[4].text == "Done."
    assert events[4].total_cost_usd == 0.04


def test_unexpected_stop_without_text_still_says_something():
    answer = make_agent(ScriptedLLM([reply(stop_reason=StopReason.OTHER)])).answer("q")

    assert answer.text == "The model stopped without giving an answer."


def test_a_fallback_model_without_prices_is_costed_at_the_configured_models_prices():
    fallback_reply = LLMResponse("Done.", [], StopReason.FINISHED, USAGE, "claude-opus-4-8", "req_1", None)

    answer = make_agent(ScriptedLLM([fallback_reply])).answer("q")

    assert answer.total_cost_usd == 0.02


def test_tools_asked_for_in_the_last_allowed_reply_still_run():
    settings = AgentSettings(**{**SETTINGS.__dict__, "max_tool_rounds": 2})
    events: list = []
    llm = ScriptedLLM([reply(tool_calls=[CALCULATE]), reply(tool_calls=[CALCULATE]), reply("answer")])

    answer = make_agent(llm, settings, events).answer("q")

    assert sum(isinstance(event, ToolCalled) for event in events) == 2
    assert len(answer.tool_calls) == 2


def test_a_failing_listener_does_not_stop_the_answer(caplog):
    def broken_listener(event):
        raise OSError("disk full")

    agent = Agent(ScriptedLLM([reply("Done.")]), [Calculator()], "system prompt", SETTINGS, [broken_listener])

    assert agent.answer("q").text == "Done."
    assert "disk full" in caplog.text


def test_tool_event_keeps_the_full_result_for_the_trace():
    long_text = "x" * 5_000

    class LongTool(BrokenTool):
        name = "long"

        def run(self, tool_input):
            return ToolResult(long_text)

    events: list = []
    llm = ScriptedLLM([reply(tool_calls=[ToolCall("call_1", "long", {})]), reply("Done.")])
    Agent(llm, [LongTool()], "system prompt", SETTINGS, [events.append]).answer("q")

    [tool_event] = [event for event in events if isinstance(event, ToolCalled)]
    assert tool_event.result == long_text


def test_a_failed_model_call_is_an_event():
    events: list = []

    make_agent(ScriptedLLM([LLMUnavailableError("Claude API error: overloaded")]), events=events).answer("q")

    assert [type(event) for event in events] == [QuestionAsked, ModelCallFailed, AnswerGiven]
    assert events[1].error == "Claude API error: overloaded"

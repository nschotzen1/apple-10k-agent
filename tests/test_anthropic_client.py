import json
import os

import anthropic
import httpx2
import pytest

from llm_clients.anthropic_client import AnthropicClient, anthropic_sdk_client
from llm_clients.llm_client import (
    LLMUnavailableError,
    StopReason,
    ToolCall,
    ToolResultsMessage,
    UserMessage,
)
from tools.calculator import Calculator
from tools.tool import ToolResult

MODEL = "claude-opus-5-5"

TOOL_USE_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [
        {"type": "thinking", "thinking": "", "signature": "signature-from-the-api"},
        {"type": "text", "text": "I will calculate it."},
        {"type": "tool_use", "id": "toolu_1", "name": "calculator", "input": {"expression": "1 + 1"}},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 10},
}
FINAL_REPLY = dict(
    TOOL_USE_REPLY,
    id="msg_2",
    content=[{"type": "text", "text": "1 + 1 = 2."}],
    stop_reason="end_turn",
)


def fake_anthropic(replies: list[dict], sent_bodies: list[dict], status_code: int = 200) -> anthropic.Anthropic:
    def handle(request: httpx2.Request) -> httpx2.Response:
        if request.content:  # the Models API check is a GET with no body
            sent_bodies.append(json.loads(request.content))
        body = replies.pop(0) if status_code == 200 else {"type": "error", "error": {"type": "api_error", "message": "boom"}}
        return httpx2.Response(status_code, json=body, headers={"request-id": "req_test"})

    return anthropic.Anthropic(
        api_key="test-key", max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    )


def make_client(replies: list[dict], sent_bodies: list[dict], status_code: int = 200) -> AnthropicClient:
    return AnthropicClient(
        fake_anthropic(replies, sent_bodies, status_code), model=MODEL, effort="high", refusal_fallback=True
    )


def test_tool_call_reply_is_read_into_neutral_fields():
    response = make_client([TOOL_USE_REPLY], []).respond("system", [UserMessage("What is 1 + 1?")], [Calculator()])

    assert response.stop_reason == StopReason.TOOL_USE
    assert response.text == "I will calculate it."
    assert response.tool_calls == [ToolCall(id="toolu_1", name="calculator", input={"expression": "1 + 1"})]
    assert (response.usage.input_tokens, response.usage.output_tokens) == (100, 20)
    assert (response.usage.cache_read_input_tokens, response.usage.cache_creation_input_tokens) == (50, 10)
    assert response.model == MODEL
    assert response.request_id == "req_test"


def test_request_carries_model_effort_strict_tools_caching_and_fallback():
    sent_bodies: list[dict] = []

    make_client([FINAL_REPLY], sent_bodies).respond("Be precise.", [UserMessage("Hi")], [Calculator()])

    body = sent_bodies[0]
    assert body["model"] == MODEL
    assert body["system"] == "Be precise."
    assert body["output_config"] == {"effort": "high"}
    assert body["fallbacks"] == "default"
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["tools"] == [
        {
            "name": "calculator",
            "description": Calculator().description,
            "input_schema": Calculator.input_schema,
            "strict": True,
        }
    ]


def test_earlier_reply_goes_back_unchanged_with_tool_results_in_one_message():
    sent_bodies: list[dict] = []
    client = make_client([TOOL_USE_REPLY, FINAL_REPLY], sent_bodies)
    question = UserMessage("What is 1 + 1?")
    first = client.respond("system", [question], [Calculator()])
    results = ToolResultsMessage([("toolu_1", ToolResult("1 + 1 = 2")), ("toolu_2", ToolResult("failed", is_error=True))])

    final = client.respond("system", [question, first, results], [Calculator()])

    messages = sent_bodies[1]["messages"]
    assert messages[0] == {"role": "user", "content": "What is 1 + 1?"}
    # Claude rejects or ignores reasoning blocks that do not come back exactly as sent.
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "signature-from-the-api"}
    assert messages[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "1 + 1 = 2", "is_error": False},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "failed", "is_error": True},
        ],
    }
    assert final.stop_reason == StopReason.FINISHED
    assert final.text == "1 + 1 = 2."



def test_a_note_beside_tool_results_goes_after_them_as_text():
    sent_bodies: list[dict] = []
    client = make_client([TOOL_USE_REPLY, FINAL_REPLY], sent_bodies)
    question = UserMessage("What is 1 + 1?")
    first = client.respond("system", [question], [Calculator()])
    results = ToolResultsMessage([("toolu_1", ToolResult("Not run", is_error=True))], note="Answer now.")

    client.respond("system", [question, first, results], [Calculator()])

    assert sent_bodies[1]["messages"][2]["content"][-1] == {"type": "text", "text": "Answer now."}

def test_fallback_is_left_out_when_switched_off():
    sent_bodies: list[dict] = []
    client = AnthropicClient(fake_anthropic([FINAL_REPLY], sent_bodies), model=MODEL, effort="low", refusal_fallback=False)

    client.respond("system", [UserMessage("Hi")], [])

    assert "fallbacks" not in sent_bodies[0]


@pytest.mark.parametrize(("api_stop_reason", "expected"), [("max_tokens", StopReason.OUTPUT_LIMIT), ("refusal", StopReason.REFUSED)])
def test_other_stop_reasons_are_mapped(api_stop_reason, expected):
    reply = dict(FINAL_REPLY, stop_reason=api_stop_reason)

    assert make_client([reply], []).respond("system", [UserMessage("Hi")], []).stop_reason == expected


def test_api_failure_becomes_llm_unavailable_with_the_reason():
    with pytest.raises(LLMUnavailableError, match="boom"):
        make_client([], [], status_code=500).respond("system", [UserMessage("Hi")], [])


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY")
def test_live_model_supports_the_configured_effort_and_rejects_a_bad_one():
    client = AnthropicClient(anthropic_sdk_client(), model=MODEL, effort="high", refusal_fallback=True)

    client.check_model_supports_effort()
    with pytest.raises(ValueError, match="effort"):
        AnthropicClient(anthropic_sdk_client(), model=MODEL, effort="extreme", refusal_fallback=True).check_model_supports_effort()


def test_effort_check_reports_an_api_failure_as_llm_unavailable():
    with pytest.raises(LLMUnavailableError, match="boom"):
        make_client([], [], status_code=500).check_model_supports_effort()

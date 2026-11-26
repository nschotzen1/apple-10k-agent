import json
import os

import httpx2
import pytest
from typesafe_sdk import TypeSafeClient

from llm_clients.jev_client import (
    ChoiceAnswer,
    ChoiceQuestion,
    JevClient,
    JevUnavailableError,
    jev_client_from_environment,
)

MODEL = "jev-1.14.0"
HEADING_OPTIONS = {"risk_category": "A title grouping risks.", "individual_risk_factor": "One specific risk."}


def fake_jev_server(answers: dict, sent_requests: list) -> TypeSafeClient:
    """An SDK client whose HTTP calls go to an in-memory handler instead of the network."""

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent_requests.append(json.loads(request.content))
        return httpx2.Response(
            200, json={"model": MODEL, "usage": {"input_tokens": 10, "output_tokens": 2}, "answers": answers}
        )

    return TypeSafeClient(api_key="test-key", model=MODEL, transport=httpx2.MockTransport(handle))


def choice_answer_json(choice: str, confidence: float) -> dict:
    return {"type": "choice", "choice": choice, "confidence": confidence, "probabilities": {choice: confidence}}


def test_choose_sends_the_state_and_one_choice_question_per_name():
    sent_requests: list = []
    client = JevClient(fake_jev_server({"h1": choice_answer_json("risk_category", 0.9)}, sent_requests))

    client.choose(
        state={"section": "Item 1A. Risk Factors"},
        questions={"h1": ChoiceQuestion(instructions="Classify heading h1.", options=HEADING_OPTIONS)},
    )

    assert sent_requests == [
        {
            "model": MODEL,
            "state": {"section": "Item 1A. Risk Factors"},
            "questions": {"h1": {"type": "choice", "instructions": "Classify heading h1.", "criteria": HEADING_OPTIONS}},
        }
    ]


def test_choose_returns_each_answer_with_its_confidence():
    answers = {"h1": choice_answer_json("risk_category", 0.83), "h2": choice_answer_json("individual_risk_factor", 1.0)}
    client = JevClient(fake_jev_server(answers, sent_requests=[]))
    question = ChoiceQuestion(instructions="Classify.", options=HEADING_OPTIONS)

    result = client.choose(state={}, questions={"h1": question, "h2": question})

    assert result == {
        "h1": ChoiceAnswer(choice="risk_category", confidence=0.83),
        "h2": ChoiceAnswer(choice="individual_risk_factor", confidence=1.0),
    }


def test_api_error_is_raised_as_jev_unavailable():
    def reject(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"detail": "bad request"})

    sdk_client = TypeSafeClient(api_key="test-key", model=MODEL, transport=httpx2.MockTransport(reject))
    question = ChoiceQuestion(instructions="Classify.", options=HEADING_OPTIONS)

    with pytest.raises(JevUnavailableError):
        JevClient(sdk_client).choose(state={}, questions={"h1": question})


def test_no_client_without_an_api_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    assert jev_client_from_environment(MODEL) is None


def test_client_is_created_when_the_api_key_is_set(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")

    assert isinstance(jev_client_from_environment(MODEL), JevClient)


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="live Jev call needs TYPESAFE_API_KEY")
def test_live_jev_tells_a_risk_category_from_a_risk_factor():
    client = jev_client_from_environment(MODEL)
    # Each heading carries an explicit id: asking about "heading 1" in an
    # unnumbered list is ambiguous (first, or index 1?) and Jev read it as first.
    headings = [
        {"id": "h1", "text": "Business Risks"},
        {"id": "h2", "text": "The Company depends on the performance of carriers and other resellers."},
    ]
    question = "In `state`, what kind of heading in the 10-K Item 1A risk factors section has id '{}'?"

    result = client.choose(
        state={"headings_in_order": headings},
        questions={heading["id"]: ChoiceQuestion(question.format(heading["id"]), HEADING_OPTIONS) for heading in headings},
    )

    assert result["h1"].choice == "risk_category"
    assert result["h2"].choice == "individual_risk_factor"

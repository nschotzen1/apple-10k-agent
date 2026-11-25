"""Ask Jev (TypeSafe) multiple-choice questions and get each answer with a confidence.

The only module that imports the TypeSafe SDK, so swapping or upgrading it
touches one file. API errors (typesafe_sdk.TypeSafeError) are left to the
caller, which knows the fallback (e.g. the heading classifier keeps its
rule-based answer).
"""

import os
from dataclasses import dataclass

from typesafe_sdk import Choice, TypeSafeClient

API_KEY_VARIABLE = "TYPESAFE_API_KEY"


@dataclass(frozen=True)
class ChoiceQuestion:
    instructions: str
    # Option name -> what that option means; Jev answers with an option name.
    options: dict[str, str]


@dataclass(frozen=True)
class ChoiceAnswer:
    choice: str
    # 0-1. Jev publishes no calibration figures, so thresholds on this are
    # measured on our own data (see config.toml).
    confidence: float


class JevClient:
    def __init__(self, sdk_client: TypeSafeClient):
        # Takes a ready SDK client so tests can pass one wired to a fake
        # HTTP server; production code uses jev_client_from_environment.
        self._sdk_client = sdk_client

    def choose(self, state: dict, questions: dict[str, ChoiceQuestion]) -> dict[str, ChoiceAnswer]:
        """Ask all questions about one shared state in a single call (Jev bills per input token)."""
        response = self._sdk_client.system_one(
            state=state,
            questions={
                name: Choice(instructions=question.instructions, criteria=question.options)
                for name, question in questions.items()
            },
        )
        return {
            name: ChoiceAnswer(choice=answer.choice, confidence=answer.confidence)
            for name, answer in response.answers.items()
        }


def jev_client_from_environment(model: str) -> JevClient | None:
    """A client for the pinned model, or None when no API key is set (Jev is optional)."""
    api_key = os.environ.get(API_KEY_VARIABLE)
    if not api_key:
        return None
    return JevClient(TypeSafeClient(api_key=api_key, model=model))

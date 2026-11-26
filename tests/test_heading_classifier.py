import os
from pathlib import Path

import pytest

from ingestion.filing_block import Block, BlockKind
from ingestion.filing_parser import parse_filing
from ingestion.heading_classifier import HeadingRole, classify_risk_headings
from ingestion.sections import label_sections
from llm_clients.jev_client import ChoiceAnswer, JevUnavailableError, jev_client_from_environment

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
RISK_FACTORS = "Item 1A. Risk Factors"
THRESHOLD = 0.7

# From tests/ground_truth.md: the 5 risk categories in Item 1A; the other 28
# Item 1A headings are individual risk factors.
RISK_CATEGORIES = [
    "Macroeconomic and Industry Risks",
    "Business Risks",
    "Legal and Regulatory Compliance Risks",
    "Financial Risks",
    "General Risks",
]

CATEGORY = Block(kind=BlockKind.HEADING, text="Business Risks", page_label="8", section=RISK_FACTORS)
RISK = Block(
    kind=BlockKind.HEADING,
    text="The Company depends on the performance of carriers and other resellers.",
    page_label="12",
    section=RISK_FACTORS,
    is_italic=True,
)


class FakeJev:
    """Stands in for JevClient: answers from a fixed list and records what it was asked."""

    def __init__(self, answers: list[ChoiceAnswer] | None = None, fails: bool = False):
        self.answers = answers or []
        self.fails = fails
        self.calls: list[dict] = []

    def choose(self, state, questions):
        self.calls.append({"state": state, "questions": questions})
        if self.fails:
            raise JevUnavailableError("service down")
        return dict(zip(questions, self.answers))


@pytest.fixture(scope="module")
def real_filing_blocks() -> list[Block]:
    return label_sections(parse_filing(FILING_PATH.read_bytes()).blocks)


def roles_by_text(blocks: list[Block], roles: dict[int, HeadingRole]) -> dict[str, HeadingRole]:
    return {blocks[index].text: role for index, role in roles.items()}


def assert_matches_ground_truth(roles_by_heading: dict[str, HeadingRole]) -> None:
    categories = [text for text, role in roles_by_heading.items() if role == HeadingRole.RISK_CATEGORY]
    risk_factors = [text for text, role in roles_by_heading.items() if role == HeadingRole.RISK_FACTOR]
    assert categories == RISK_CATEGORIES
    assert len(risk_factors) == 28


# --- Real filing ---


def test_rules_alone_match_the_ground_truth(real_filing_blocks):
    roles = classify_risk_headings(real_filing_blocks, jev_client=None, min_confidence_to_override_rules=THRESHOLD)

    assert_matches_ground_truth(roles_by_text(real_filing_blocks, roles))


def test_only_headings_inside_item_1a_are_classified(real_filing_blocks):
    roles = classify_risk_headings(real_filing_blocks, jev_client=None, min_confidence_to_override_rules=THRESHOLD)

    assert len(roles) == 33
    assert all(real_filing_blocks[index].section == RISK_FACTORS for index in roles)


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="live Jev call needs TYPESAFE_API_KEY")
def test_rules_checked_by_live_jev_match_the_ground_truth(real_filing_blocks):
    jev = jev_client_from_environment("jev-1.14.0")

    roles = classify_risk_headings(real_filing_blocks, jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert_matches_ground_truth(roles_by_text(real_filing_blocks, roles))


# --- Rules and Jev combined, with a fake Jev ---


def test_jev_is_asked_once_about_all_headings_with_explicit_ids():
    jev = FakeJev([ChoiceAnswer("risk_category", 0.95), ChoiceAnswer("individual_risk_factor", 0.95)])

    classify_risk_headings([CATEGORY, RISK], jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert len(jev.calls) == 1
    heading_ids = [heading["id"] for heading in jev.calls[0]["state"]["headings_in_order"]]
    assert list(jev.calls[0]["questions"]) == heading_ids
    assert all(heading_id in question.instructions for heading_id, question in jev.calls[0]["questions"].items())


def test_agreeing_rules_and_jev_give_their_shared_answer():
    jev = FakeJev([ChoiceAnswer("risk_category", 0.95), ChoiceAnswer("individual_risk_factor", 0.95)])

    roles = classify_risk_headings([CATEGORY, RISK], jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert roles == {0: HeadingRole.RISK_CATEGORY, 1: HeadingRole.RISK_FACTOR}


def test_confident_jev_overrides_the_rules_with_a_warning(caplog):
    jev = FakeJev([ChoiceAnswer("other_heading", 0.9)])

    roles = classify_risk_headings([CATEGORY], jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert roles == {0: HeadingRole.OTHER}
    assert "Business Risks" in caplog.text


def test_unconfident_jev_does_not_override_the_rules_but_is_logged(caplog):
    jev = FakeJev([ChoiceAnswer("individual_risk_factor", 0.6)])

    roles = classify_risk_headings([CATEGORY], jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert roles == {0: HeadingRole.RISK_CATEGORY}
    assert "Business Risks" in caplog.text


def test_when_rules_disagree_jev_decides_at_any_confidence():
    # Italic says risk factor; no final "." says category.
    italic_title = Block(kind=BlockKind.HEADING, text="Supply Risks", page_label="9", section=RISK_FACTORS, is_italic=True)
    jev = FakeJev([ChoiceAnswer("risk_category", 0.55)])

    roles = classify_risk_headings([italic_title], jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert roles == {0: HeadingRole.RISK_CATEGORY}


def test_when_rules_disagree_without_jev_the_sentence_rule_wins_with_a_warning(caplog):
    plain_sentence = Block(
        kind=BlockKind.HEADING, text="The Company faces supply risks.", page_label="9", section=RISK_FACTORS
    )

    roles = classify_risk_headings([plain_sentence], jev_client=None, min_confidence_to_override_rules=THRESHOLD)

    assert roles == {0: HeadingRole.RISK_FACTOR}
    assert "The Company faces supply risks." in caplog.text


def test_jev_failure_falls_back_to_the_rules_with_a_warning(caplog):
    jev = FakeJev(fails=True)

    roles = classify_risk_headings([CATEGORY, RISK], jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert roles == {0: HeadingRole.RISK_CATEGORY, 1: HeadingRole.RISK_FACTOR}
    assert "service down" in caplog.text


def test_no_item_1a_headings_means_no_jev_call():
    jev = FakeJev()
    mdna_heading = Block(kind=BlockKind.HEADING, text="Gross Margin", page_label="27", section="Item 7. MD&A")

    roles = classify_risk_headings([mdna_heading], jev_client=jev, min_confidence_to_override_rules=THRESHOLD)

    assert roles == {}
    assert jev.calls == []

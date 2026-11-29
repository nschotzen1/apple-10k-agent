from pathlib import Path

import pytest

from ingestion.parsing.filing_block import Block, BlockKind
from ingestion.parsing.filing_parser import parse_filing
from ingestion.document_context.heading_classifier import HeadingRole, classify_risk_headings
from ingestion.document_context.sections import label_sections

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
RISK_FACTORS = "Item 1A. Risk Factors"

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


@pytest.fixture(scope="module")
def real_filing_blocks() -> list[Block]:
    return label_sections(parse_filing(FILING_PATH.read_bytes()).blocks)


def roles_by_text(blocks: list[Block], roles: dict[int, HeadingRole]) -> dict[str, HeadingRole]:
    return {blocks[index].text: role for index, role in roles.items()}


# --- Real filing ---


def test_rules_match_the_ground_truth(real_filing_blocks):
    roles = roles_by_text(real_filing_blocks, classify_risk_headings(real_filing_blocks))

    categories = [text for text, role in roles.items() if role == HeadingRole.RISK_CATEGORY]
    risk_factors = [text for text, role in roles.items() if role == HeadingRole.RISK_FACTOR]
    assert categories == RISK_CATEGORIES
    assert len(risk_factors) == 28


def test_only_headings_inside_item_1a_are_classified(real_filing_blocks):
    roles = classify_risk_headings(real_filing_blocks)

    assert len(roles) == 33
    assert all(real_filing_blocks[index].section == RISK_FACTORS for index in roles)


def test_rules_agree_on_a_plain_category_and_an_italic_sentence():
    assert classify_risk_headings([CATEGORY, RISK]) == {0: HeadingRole.RISK_CATEGORY, 1: HeadingRole.RISK_FACTOR}


# --- When the two rules disagree ---


def test_plain_sentence_is_a_risk_factor_by_the_sentence_rule_with_a_warning(caplog):
    plain_sentence = Block(
        kind=BlockKind.HEADING, text="The Company faces supply risks.", page_label="9", section=RISK_FACTORS
    )

    roles = classify_risk_headings([plain_sentence])

    assert roles == {0: HeadingRole.RISK_FACTOR}
    assert "The Company faces supply risks." in caplog.text


def test_italic_title_is_a_category_by_the_sentence_rule_with_a_warning(caplog):
    italic_title = Block(kind=BlockKind.HEADING, text="General Risks", page_label="19", section=RISK_FACTORS, is_italic=True)

    roles = classify_risk_headings([italic_title])

    assert roles == {0: HeadingRole.RISK_CATEGORY}
    assert "General Risks" in caplog.text


def test_headings_outside_item_1a_are_not_classified():
    mdna_heading = Block(kind=BlockKind.HEADING, text="Gross Margin", page_label="27", section="Item 7. MD&A")

    assert classify_risk_headings([mdna_heading]) == {}

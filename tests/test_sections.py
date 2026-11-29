from pathlib import Path

import pytest

from ingestion.parsing.filing_block import Block, BlockKind
from ingestion.parsing.filing_parser import parse_filing
from ingestion.document_context.sections import FRONT_MATTER_SECTION, item_number, label_sections

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
RISK_FACTORS = "Item 1A. Risk Factors"
MD_AND_A = "Item 7. Management’s Discussion and Analysis of Financial Condition and Results of Operations"
FINANCIAL_STATEMENTS = "Item 8. Financial Statements and Supplementary Data"


@pytest.fixture(scope="module")
def labelled_blocks() -> list[Block]:
    return label_sections(parse_filing(FILING_PATH.read_bytes()).blocks)


def heading(text: str) -> Block:
    return Block(kind=BlockKind.HEADING, text=text, page_label="1")


def paragraph(text: str) -> Block:
    return Block(kind=BlockKind.PARAGRAPH, text=text, page_label="1")


def first_block_starting_with(blocks: list[Block], text_start: str) -> Block:
    return next(block for block in blocks if block.text.startswith(text_start))


# --- Real filing: facts from tests/ground_truth.md ---


def test_real_filing_has_the_23_items_in_filing_order(labelled_blocks):
    item_sections = []
    for block in labelled_blocks:
        if block.section and block.section.startswith("Item") and block.section not in item_sections:
            item_sections.append(block.section)

    assert len(item_sections) == 23
    assert item_sections[0] == "Item 1. Business"
    assert item_sections[1] == RISK_FACTORS
    assert item_sections[-1] == "Item 16. Form 10-K Summary"


def test_first_risk_factor_is_in_item_1a(labelled_blocks):
    block = first_block_starting_with(labelled_blocks, "The Company’s operations and performance depend")

    assert block.section == RISK_FACTORS


def test_gross_margin_discussion_is_in_item_7(labelled_blocks):
    block = next(b for b in labelled_blocks if b.kind == BlockKind.HEADING and b.text == "Gross Margin")

    assert block.section == MD_AND_A
    assert block.page_label == "27"


def test_income_statement_is_in_item_8(labelled_blocks):
    income_statement = next(
        block
        for block in labelled_blocks
        if block.kind == BlockKind.TABLE and "Research and development" in block.text and "Total net sales" in block.text
    )

    assert income_statement.section == FINANCIAL_STATEMENTS


def test_cover_page_and_table_of_contents_are_front_matter(labelled_blocks):
    table_of_contents = first_block_starting_with(labelled_blocks, "|  | Page |\n|---|---|\n| Part I |")
    shares_outstanding = first_block_starting_with(labelled_blocks, "14,532,182,000 shares of common stock")

    assert table_of_contents.section == FRONT_MATTER_SECTION
    assert shares_outstanding.section == FRONT_MATTER_SECTION


def test_signatures_are_not_part_of_item_16(labelled_blocks):
    block = first_block_starting_with(labelled_blocks, "Pursuant to the requirements of Section 13 or 15(d)")

    assert block.section == "SIGNATURES"


# --- Small hand-written block lists for each rule ---


def test_item_heading_starts_a_section_for_itself_and_following_blocks():
    blocks = label_sections([heading("Item 7. MD&A"), paragraph("Sales rose.")])

    assert [block.section for block in blocks] == ["Item 7. MD&A", "Item 7. MD&A"]


def test_part_heading_ends_the_previous_item_without_starting_one():
    blocks = label_sections([heading("Item 4. Mine Safety"), heading("PART II"), heading("Item 5. Market")])

    assert [block.section for block in blocks] == ["Item 4. Mine Safety", None, "Item 5. Market"]


def test_paragraph_mentioning_an_item_does_not_start_a_section():
    blocks = label_sections([heading("Item 7. MD&A"), paragraph("Item 1A. Risk Factors is discussed elsewhere.")])

    assert blocks[1].section == "Item 7. MD&A"


def test_uppercase_item_heading_is_recognised():
    blocks = label_sections([heading("ITEM 1A. RISK FACTORS")])

    assert blocks[0].section == "ITEM 1A. RISK FACTORS"


def test_labelling_keeps_text_kind_and_page():
    original = paragraph("Sales rose.")

    labelled = label_sections([heading("Item 7. MD&A"), original])[1]

    assert (labelled.kind, labelled.text, labelled.page_label) == (original.kind, original.text, original.page_label)


def test_item_number_is_read_from_the_section_title():
    assert [item_number(title) for title in [RISK_FACTORS, "ITEM 7. MD&A", FRONT_MATTER_SECTION, None]] == ["1A", "7", None, None]

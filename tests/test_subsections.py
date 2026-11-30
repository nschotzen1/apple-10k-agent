from pathlib import Path

import pytest

from ingestion.parsing.filing_block import Block, BlockKind
from ingestion.parsing.filing_parser import parse_filing
from ingestion.document_context.heading_classifier import HeadingRole, classify_risk_headings
from ingestion.document_context.sections import label_sections
from ingestion.document_context.subsections import label_subsections

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
FIRST_RISK_HEADING = (
    "The Company’s operations and performance depend significantly "
    "on global and regional economic conditions."
)
FINANCIAL_STATEMENTS = "Item 8. Financial Statements and Supplementary Data"


@pytest.fixture(scope="module")
def labelled_blocks() -> list[Block]:
    blocks = label_sections(parse_filing(FILING_PATH.read_bytes()).blocks)
    heading_roles = classify_risk_headings(blocks)
    return label_subsections(blocks, heading_roles)


def block_after(blocks: list[Block], text: str) -> Block:
    index = next(index for index, block in enumerate(blocks) if block.text == text)
    return blocks[index + 1]


def heading(text: str, section: str) -> Block:
    return Block(kind=BlockKind.HEADING, text=text, page_label="1", section=section)


def paragraph(text: str, section: str) -> Block:
    return Block(kind=BlockKind.PARAGRAPH, text=text, page_label="1", section=section)


# --- Real filing ---


def test_risk_factor_heading_and_its_body_share_the_risk_as_subsection(labelled_blocks):
    heading_block = next(block for block in labelled_blocks if block.text == FIRST_RISK_HEADING)
    body = block_after(labelled_blocks, FIRST_RISK_HEADING)

    assert heading_block.subsection == FIRST_RISK_HEADING
    assert body.subsection == FIRST_RISK_HEADING


def test_risk_category_heading_has_no_subsection(labelled_blocks):
    category = next(block for block in labelled_blocks if block.text == "Business Risks")

    assert category.subsection is None


def test_income_statement_table_is_under_its_statement_title(labelled_blocks):
    income_statement = next(
        block
        for block in labelled_blocks
        if block.kind == BlockKind.TABLE and "Research and development" in block.text and "Total net sales" in block.text
    )

    assert income_statement.subsection == "CONSOLIDATED STATEMENTS OF OPERATIONS"


def test_mdna_gross_margin_discussion_is_under_its_heading(labelled_blocks):
    assert block_after(labelled_blocks, "Gross Margin").subsection == "Gross Margin"


def test_note_inner_headings_stay_under_the_note(labelled_blocks):
    # "Inventories" is an inner heading of Note 1, not a subsection of its own.
    assert block_after(labelled_blocks, "Inventories").subsection == "Note 1 – Summary of Significant Accounting Policies"


def test_auditor_report_is_not_filed_under_the_last_note(labelled_blocks):
    opinion = next(block for block in labelled_blocks if block.text == "Opinion on the Financial Statements")

    assert opinion.subsection == "Report of Independent Registered Public Accounting Firm"


def test_sections_without_subsection_rules_have_none(labelled_blocks):
    business_blocks = [block for block in labelled_blocks if block.section == "Item 1. Business"]

    assert business_blocks
    assert all(block.subsection is None for block in business_blocks)


# --- Small hand-written block lists ---


def test_repeated_company_name_heading_does_not_start_a_subsection():
    blocks = [
        heading("CONSOLIDATED BALANCE SHEETS", FINANCIAL_STATEMENTS),
        heading("Apple Inc.", FINANCIAL_STATEMENTS),
        paragraph("Total assets", FINANCIAL_STATEMENTS),
    ]

    labelled = label_subsections(blocks, heading_roles={})

    assert [block.subsection for block in labelled] == ["CONSOLIDATED BALANCE SHEETS"] * 3



def test_heading_right_before_a_new_unit_belongs_to_that_unit():
    # Each statement page opens with "Apple Inc." above the statement's
    # title; it must not stretch the previous statement onto this page.
    blocks = [
        heading("CONSOLIDATED STATEMENTS OF OPERATIONS", FINANCIAL_STATEMENTS),
        paragraph("Net income", FINANCIAL_STATEMENTS),
        heading("Apple Inc.", FINANCIAL_STATEMENTS),
        heading("CONSOLIDATED BALANCE SHEETS", FINANCIAL_STATEMENTS),
    ]

    labelled = label_subsections(blocks, heading_roles={})

    assert [block.subsection for block in labelled] == [
        "CONSOLIDATED STATEMENTS OF OPERATIONS",
        "CONSOLIDATED STATEMENTS OF OPERATIONS",
        "CONSOLIDATED BALANCE SHEETS",
        "CONSOLIDATED BALANCE SHEETS",
    ]


def test_income_statement_ends_on_its_own_page(labelled_blocks):
    pages = {block.page_label for block in labelled_blocks if block.subsection == "CONSOLIDATED STATEMENTS OF OPERATIONS"}

    assert pages == {"32"}

def test_subsection_does_not_carry_into_the_next_section():
    blocks = [
        heading("Note 14 – Segment Information", FINANCIAL_STATEMENTS),
        heading("Item 9. Changes in Accountants", "Item 9. Changes in Accountants"),
    ]

    labelled = label_subsections(blocks, heading_roles={})

    assert labelled[1].subsection is None


def test_item_title_itself_does_not_start_a_subsection():
    blocks = [heading("Item 7. MD&A", "Item 7. MD&A"), heading("Gross Margin", "Item 7. MD&A")]

    labelled = label_subsections(blocks, heading_roles={})

    assert [block.subsection for block in labelled] == [None, "Gross Margin"]


def test_risk_category_ends_the_previous_risk_factor():
    section = "Item 1A. Risk Factors"
    blocks = [
        heading("The Company faces risk A.", section),
        paragraph("Details of A.", section),
        heading("Financial Risks", section),
    ]
    roles = {0: HeadingRole.RISK_FACTOR, 2: HeadingRole.RISK_CATEGORY}

    labelled = label_subsections(blocks, roles)

    assert [block.subsection for block in labelled] == ["The Company faces risk A.", "The Company faces risk A.", None]


def test_risk_factor_blocks_carry_their_risk_category(labelled_blocks):
    heading_block = next(block for block in labelled_blocks if block.text == FIRST_RISK_HEADING)
    body = block_after(labelled_blocks, FIRST_RISK_HEADING)
    last_risk = next(block for block in labelled_blocks if block.text.startswith("The price of the Company’s stock"))

    assert heading_block.risk_category == "Macroeconomic and Industry Risks"
    assert body.risk_category == "Macroeconomic and Industry Risks"
    assert last_risk.risk_category == "General Risks"


def test_risk_category_does_not_carry_outside_item_1a(labelled_blocks):
    gross_margin = next(block for block in labelled_blocks if block.text == "Gross Margin")

    assert gross_margin.risk_category is None

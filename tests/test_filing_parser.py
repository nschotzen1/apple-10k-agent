from pathlib import Path

import pytest

from ingestion.parsing.filing_block import Block, BlockKind
from ingestion.parsing.filing_parser import parse_filing

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
PAGE_BREAK_AFTER = '<hr style="page-break-after:always">'
BOLD = 'style="font-weight:700"'
REGULAR = 'style="font-weight:400"'

FIRST_RISK_HEADING = (
    "The Company’s operations and performance depend significantly "
    "on global and regional economic conditions."
)
THIRD_RISK_HEADING_START = "Global markets for the Company’s products and services are highly competitive"


@pytest.fixture(scope="module")
def real_filing_blocks() -> list[Block]:
    # Parsed once for the module: the real filing takes about half a second.
    return parse_filing(FILING_PATH.read_bytes()).blocks


def parse_body(body_html: str) -> list[Block]:
    return parse_filing(f"<html><body>{body_html}</body></html>".encode("utf-8")).blocks


# --- Real filing: facts from tests/ground_truth.md ---


def test_real_filing_records_its_encoding():
    parsed = parse_filing(FILING_PATH.read_bytes())

    assert parsed.encoding == "ascii"
    assert parsed.has_undecodable_characters is False


def test_first_risk_factor_is_a_heading_on_page_6(real_filing_blocks):
    block = next(block for block in real_filing_blocks if block.text == FIRST_RISK_HEADING)

    assert block.kind == BlockKind.HEADING
    assert block.page_label == "6"


def test_third_risk_factor_is_a_heading_on_page_7(real_filing_blocks):
    block = next(block for block in real_filing_blocks if block.text.startswith(THIRD_RISK_HEADING_START))

    assert block.kind == BlockKind.HEADING
    assert block.page_label == "7"


def test_risk_factor_body_text_is_a_paragraph(real_filing_blocks):
    block = next(block for block in real_filing_blocks if block.text.startswith("Adverse macroeconomic conditions"))

    assert block.kind == BlockKind.PARAGRAPH


def test_income_statement_is_one_table_on_page_32_with_rd_and_net_sales(real_filing_blocks):
    income_statement = next(
        block
        for block in real_filing_blocks
        if block.kind == BlockKind.TABLE and "Research and development" in block.text and "Total net sales" in block.text
    )

    # Whole rows, so a value attached to the wrong row or year would fail.
    rows = income_statement.text.split("\n")
    assert income_statement.page_label == "32"
    assert rows[0] == (
        "|  | Years Ended September 26, 2026 | Years Ended September 27, 2025 | Years Ended September 28, 2024 |"
    )
    assert "| Research and development | 45,765 | 34,550 | 31,370 |" in rows
    assert "| Total net sales | 478,834 | 416,161 | 391,035 |" in rows


def table_rows_on_page(blocks: list[Block], page: str, containing: str) -> list[str]:
    table = next(
        block for block in blocks if block.kind == BlockKind.TABLE and block.page_label == page and containing in block.text
    )
    return table.text.split("\n")


def test_gross_margin_percentages_take_the_years_of_the_table_above(real_filing_blocks):
    # p. 27: the percentage table has no header row of its own.
    rows = table_rows_on_page(real_filing_blocks, "27", "Total gross margin percentage")

    assert rows[0] == "|  | 2026 | 2025 | 2024 |"
    assert "| Total gross margin percentage | 48.8% | 46.9% | 46.2% |" in rows


def test_row_with_blank_change_cells_stays_under_the_right_years(real_filing_blocks):
    # p. 27: the R&D share row has no "Change" values; dropping the blanks
    # used to put FY2025's 8% under "Change".
    rows = table_rows_on_page(real_filing_blocks, "27", "Research and development")

    assert rows[0] == "|  | 2026 | Change | 2025 | Change | 2024 |"
    assert "| Research and development | $45,765 | 32% | $34,550 | 10% | $31,370 |" in rows
    assert "| Percentage of total net sales | 10% |  | 8% |  | 8% |" in rows


def test_hidden_xbrl_header_is_not_a_block(real_filing_blocks):
    # The hidden header starts with the document id, then "false 2026 FY".
    assert not any(block.text.startswith("aapl-20260926") for block in real_filing_blocks)


def test_real_filing_has_no_empty_blocks(real_filing_blocks):
    assert all(block.text for block in real_filing_blocks)


# --- Small hand-written HTML for each rule ---


def test_nested_containers_give_one_block_per_innermost_div():
    blocks = parse_body(f"<div><div><span {REGULAR}>First</span></div><div><span {REGULAR}>Second</span></div></div>")

    assert [block.text for block in blocks] == ["First", "Second"]


def test_xbrl_wrapper_is_looked_through():
    blocks = parse_body(f'<ix:nonnumeric name="x"><div><span {REGULAR}>Wrapped text</span></div></ix:nonnumeric>')

    assert [block.text for block in blocks] == ["Wrapped text"]


def test_all_bold_text_is_a_heading():
    blocks = parse_body(f"<div><span {BOLD}>Macroeconomic and Industry Risks</span></div>")

    assert blocks[0].kind == BlockKind.HEADING


@pytest.mark.parametrize("weight", ["normal", "400", "599"])
def test_inner_non_bold_weight_overrides_bold_ancestor(weight):
    blocks = parse_body(f'<div {BOLD}><span style="font-weight:{weight}">plain</span></div>')

    assert blocks[0].kind == BlockKind.PARAGRAPH


@pytest.mark.parametrize("tag", ["b", "strong"])
def test_bold_tags_make_text_a_heading(tag):
    blocks = parse_body(f"<div><{tag}>Important heading</{tag}></div>")

    assert blocks[0].kind == BlockKind.HEADING


@pytest.mark.parametrize("tag", ["b", "strong"])
def test_inner_weight_overrides_bold_tag(tag):
    blocks = parse_body(f'<div><{tag}><span style="font-weight:normal">plain</span></{tag}></div>')

    assert blocks[0].kind == BlockKind.PARAGRAPH


@pytest.mark.parametrize("tag", ["b", "strong"])
def test_bold_tag_overrides_outer_non_bold_weight(tag):
    blocks = parse_body(f'<div {REGULAR}><{tag}>Important heading</{tag}></div>')

    assert blocks[0].kind == BlockKind.HEADING


@pytest.mark.parametrize("tag", ["b", "strong"])
def test_non_bold_weight_on_bold_tag_overrides_tag(tag):
    blocks = parse_body(f'<div><{tag} style="font-weight:normal">plain</{tag}></div>')

    assert blocks[0].kind == BlockKind.PARAGRAPH


def test_bold_lead_in_inside_a_paragraph_is_still_a_paragraph():
    blocks = parse_body(f"<div><span {BOLD}>Products:</span><span {REGULAR}> iPhone and Mac.</span></div>")

    assert blocks[0].kind == BlockKind.PARAGRAPH


def test_table_is_one_block_with_rows_of_cells_joined_by_pipes():
    table = (
        "<div><table>"
        "<tr><td>Research and development</td><td>$</td><td>45,765</td><td></td></tr>"
        "<tr><td>Total net sales</td><td>$</td><td>478,834</td><td></td></tr>"
        "</table></div>"
    )

    blocks = parse_body(table)

    assert len(blocks) == 1
    assert blocks[0].kind == BlockKind.TABLE
    assert blocks[0].text == "Research and development | $ | 45,765\nTotal net sales | $ | 478,834"


def test_hidden_elements_and_hidden_table_cells_are_skipped():
    html = (
        f'<div style="display:none"><span {REGULAR}>Hidden</span></div>'
        f'<table><tr><td>Visible</td><td style="display: none">Hidden cell</td></tr></table>'
    )

    blocks = parse_body(html)

    assert [block.text for block in blocks] == ["Visible"]


def test_blocks_carry_their_page_label():
    html = f"<div>Page one text</div><div>1</div>{PAGE_BREAK_AFTER}<div>Page two text</div><div>2</div>"

    blocks = parse_body(html)

    assert [(block.text, block.page_label) for block in blocks] == [("Page one text", "1"), ("Page two text", "2")]


def test_nested_footer_preserves_body_block_and_page_label():
    html = f"<div><p>Important filing text</p><p>Apple | 1</p></div>{PAGE_BREAK_AFTER}<div>next</div>"

    blocks = parse_body(html)

    assert [(block.text, block.page_label) for block in blocks] == [("Important filing text", "1"), ("next", None)]


def test_page_numbering_problems_are_logged_as_warnings(caplog):
    html = f"<div>Text</div><div>1</div>{PAGE_BREAK_AFTER}<div>Text</div><div>3</div>"

    parse_body(html)

    assert "Page label 3 follows 1" in caplog.text


def test_line_break_inside_text_becomes_a_space():
    blocks = parse_body("<table><tr><td>September 26,<br>2026</td></tr></table>")

    assert blocks[0].text == "September 26, 2026"


def test_risk_factor_heading_is_italic_and_risk_category_is_not(real_filing_blocks):
    risk_factor = next(block for block in real_filing_blocks if block.text == FIRST_RISK_HEADING)
    risk_category = next(block for block in real_filing_blocks if block.text == "Business Risks")

    assert risk_factor.is_italic is True
    assert risk_category.is_italic is False


@pytest.mark.parametrize(
    "html",
    [
        '<div><span style="font-style:italic">Products Gross Margin</span></div>',
        "<div><i>Products Gross Margin</i></div>",
        "<div><em>Products Gross Margin</em></div>",
    ],
)
def test_all_italic_text_is_italic(html):
    assert parse_body(html)[0].is_italic is True


def test_italic_lead_in_does_not_make_a_paragraph_italic():
    blocks = parse_body('<div><span style="font-style:italic">Note:</span><span> plain text.</span></div>')

    assert blocks[0].is_italic is False


def test_inner_normal_style_overrides_italic_ancestor():
    blocks = parse_body('<div style="font-style:italic"><span style="font-style:normal">plain</span></div>')

    assert blocks[0].is_italic is False


def test_header_is_not_inherited_across_text_between_tables():
    years = "<tr><td></td><td>2026</td></tr><tr><td>Sales</td><td>1</td></tr>"
    no_header = "<tr><td>Margin</td><td>2</td></tr>"
    html = f"<table>{years}</table><div>Some text in between.</div><table>{no_header}</table>"

    blocks = parse_body(html)

    assert blocks[2].text == "Margin | 2"


def test_header_is_inherited_by_the_table_right_after():
    years = "<tr><td></td><td>2026</td></tr><tr><td>Sales</td><td>1</td></tr>"
    no_header = "<tr><td>Margin</td><td>2</td></tr>"

    blocks = parse_body(f"<table>{years}</table><table>{no_header}</table>")

    assert blocks[1].text == "|  | 2026 |\n|---|---|\n| Margin | 2 |"


def test_ingest_log_counts_tables_by_header_source(caplog):
    caplog.set_level("INFO")
    years = "<tr><td></td><td>2026</td></tr><tr><td>Sales</td><td>1</td></tr>"
    no_header = "<tr><td>Margin</td><td>2</td></tr>"

    parse_body(f"<table>{years}</table><table>{no_header}</table><div>Text</div><table>{no_header}</table>")

    assert "Tables: 1 with a header, 1 inherited, 1 without (pages: None)" in caplog.text

from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from ingestion.parsing.decoding import decode_filing
from ingestion.parsing.filing_parser import load_document
from ingestion.parsing.pages import Page, page_label_problems, split_into_pages

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
PAGE_BREAK_AFTER = '<hr style="page-break-after:always">'


def parse_html(html: str) -> BeautifulSoup:
    return load_document(html)


def parse_real_filing() -> BeautifulSoup:
    return parse_html(decode_filing(FILING_PATH.read_bytes()).text)


def page_text(page: Page) -> str:
    element_texts = (element.get_text(" ", strip=True) for element in page.elements)
    return " ".join(text for text in element_texts if text)


def test_real_filing_has_unnumbered_cover_and_contents_then_pages_1_to_63():
    pages = split_into_pages(parse_real_filing())

    expected_labels = [None, None] + [str(number) for number in range(1, 64)]
    assert [page.label for page in pages] == expected_labels


def test_real_filing_footers_are_removed_from_page_content():
    pages = split_into_pages(parse_real_filing())

    assert not any("Form 10-K |" in page_text(page) for page in pages)


def test_real_filing_risk_factors_heading_is_on_page_5():
    pages = split_into_pages(parse_real_filing())

    page_5 = next(page for page in pages if page.label == "5")
    assert "Item 1A." in page_text(page_5)


def test_pages_without_footers_have_no_label():
    html = f"<body><div>First</div>{PAGE_BREAK_AFTER}<div>Second</div>{PAGE_BREAK_AFTER}<div>Third</div></body>"

    pages = split_into_pages(parse_html(html))

    assert [page.label for page in pages] == [None, None, None]
    assert [page_text(page) for page in pages] == ["First", "Second", "Third"]


def test_page_break_before_starts_a_new_page_with_that_element():
    html = '<body><div>First</div><div style="page-break-before: always">Second</div></body>'

    pages = split_into_pages(parse_html(html))

    assert [page_text(page) for page in pages] == ["First", "Second"]


def test_break_at_end_of_document_does_not_create_an_empty_page():
    html = f"<body><div>Only page</div><div>7</div>{PAGE_BREAK_AFTER}</body>"

    pages = split_into_pages(parse_html(html))

    assert len(pages) == 1
    assert pages[0].label == "7"


@pytest.mark.parametrize("body_text, footer", [
    ("Important filing text", "Apple | 1"),
    ("Important filing text", "1"),
    ("Important filing text " * 5, "Apple | 1"),
])
def test_nested_footer_is_removed_without_removing_body_text(body_text, footer):
    html = f"<body><div><p>{body_text}</p><p>{footer}</p></div>{PAGE_BREAK_AFTER}<div>next</div></body>"

    pages = split_into_pages(parse_html(html))

    assert [page.label for page in pages] == ["1", None]
    assert [page_text(page) for page in pages] == [body_text.strip(), "next"]


def test_short_line_ending_in_a_number_is_not_mistaken_for_a_page_label():
    html = f"<body><div>Body text.</div><div>See Note 5</div>{PAGE_BREAK_AFTER}</body>"

    pages = split_into_pages(parse_html(html))

    assert pages[0].label is None
    assert "See Note 5" in page_text(pages[0])


def test_consecutive_labels_have_no_problems():
    pages = [Page(label=label, elements=[]) for label in [None, "1", "2", "3"]]

    assert page_label_problems(pages) == []


def test_gap_in_labels_is_reported():
    pages = [Page(label=label, elements=[]) for label in ["1", "2", "4"]]

    problems = page_label_problems(pages)

    assert len(problems) == 1
    assert "4" in problems[0] and "2" in problems[0]


def test_repeated_label_is_reported():
    pages = [Page(label=label, elements=[]) for label in ["1", "1"]]

    assert len(page_label_problems(pages)) == 1


def test_real_filing_page_numbering_has_no_problems():
    pages = split_into_pages(parse_real_filing())

    assert page_label_problems(pages) == []

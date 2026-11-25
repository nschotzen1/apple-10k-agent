"""Turn an HTML filing's raw bytes into an ordered list of blocks with page labels."""

import logging
import re
import warnings
from collections.abc import Callable, Iterator

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

from ingestion.decoding import decode_filing
from ingestion.filing_block import Block, BlockKind, ParsedFiling
from ingestion.pages import page_label_problems, split_into_pages

logger = logging.getLogger(__name__)

# Tags that hold a paragraph or table of their own. An element containing
# any of these is a container to look through, not a block.
BLOCK_TAGS = ["div", "p", "table"]

# CSS font-weight 600 and above renders as bold.
MIN_BOLD_FONT_WEIGHT = 600

FONT_WEIGHT_PATTERN = re.compile(r"font-weight:\s*(\d+|bold|normal)")
FONT_STYLE_PATTERN = re.compile(r"font-style:\s*(italic|oblique|normal)")
WHITESPACE_RUN = re.compile(r"\s+")


def parse_filing(raw_bytes: bytes) -> ParsedFiling:
    decoded = decode_filing(raw_bytes)
    document = load_document(decoded.text)
    _remove_hidden_elements(document)
    _replace_line_breaks_with_spaces(document)

    pages = split_into_pages(document)
    for problem in page_label_problems(pages):
        logger.warning(problem)

    blocks = [
        block
        for page in pages
        for element in page.elements
        for block in _blocks_from(element, page.label)
    ]
    return ParsedFiling(
        blocks=blocks,
        encoding=decoded.encoding,
        has_undecodable_characters=decoded.has_undecodable_characters,
    )


def load_document(html_text: str) -> BeautifulSoup:
    # EDGAR files start with an <?xml?> line, which makes BeautifulSoup warn.
    # The HTML parser still reads them correctly and, unlike the XML parser,
    # tolerates the malformed markup some filers produce.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        return BeautifulSoup(html_text, "lxml")


def _remove_hidden_elements(document: BeautifulSoup) -> None:
    # Hidden content (the Inline XBRL header, hidden table cells) is never
    # shown to a reader, so it must never be cited.
    for element in document.find_all(style=_is_hidden_style):
        element.decompose()


def _replace_line_breaks_with_spaces(document: BeautifulSoup) -> None:
    # Text is joined without separators (see _clean_text), so a <br> would
    # otherwise glue words together: "September 26,<br>2026" -> "26,2026".
    for line_break in document.find_all("br"):
        line_break.replace_with(" ")


def _is_hidden_style(style: str | None) -> bool:
    return style is not None and "display:none" in style.replace(" ", "").lower()


def _blocks_from(element: Tag, page_label: str | None) -> Iterator[Block]:
    # Known limit: text sitting directly in a container, next to nested
    # divs, is skipped. Not seen in Apple's filing.
    if element.name == "table":
        table_text = _table_text(element)
        if table_text:
            yield Block(kind=BlockKind.TABLE, text=table_text, page_label=page_label)
    elif element.find(BLOCK_TAGS):
        for child in element.find_all(recursive=False):
            yield from _blocks_from(child, page_label)
    else:
        text = _clean_text(element)
        if text:
            kind = BlockKind.HEADING if _all_visible_text_is(element, _is_bold) else BlockKind.PARAGRAPH
            is_italic = _all_visible_text_is(element, _is_italic)
            yield Block(kind=kind, text=text, page_label=page_label, is_italic=is_italic)


def _table_text(table: Tag) -> str:
    # Phase 1 keeps rows and cells in order; proper markdown tables with
    # headers are Phase 2 (bonus 1). Empty cells are spacers in SEC tables.
    row_lines = []
    for row in table.find_all("tr"):
        cell_texts = [_clean_text(cell) for cell in row.find_all(["td", "th"])]
        non_empty_cells = [text for text in cell_texts if text]
        if non_empty_cells:
            row_lines.append(" | ".join(non_empty_cells))
    return "\n".join(row_lines)


def _clean_text(element: Tag) -> str:
    # No separator between strings: SEC filings split runs of one word across
    # spans, so adding spaces would break words apart.
    return WHITESPACE_RUN.sub(" ", element.get_text()).strip()


def _all_visible_text_is(element: Tag, is_styled: Callable[[NavigableString], bool]) -> bool:
    # All, not any: a bold or italic lead-in ("Products:") does not make a
    # paragraph a heading.
    visible_strings = [string for string in element.find_all(string=True) if string.strip()]
    return bool(visible_strings) and all(is_styled(string) for string in visible_strings)


def _is_bold(string: NavigableString) -> bool:
    """Bold if the nearest ancestor that sets a font-weight sets a bold one."""
    for ancestor in string.parents:
        match = FONT_WEIGHT_PATTERN.search(ancestor.get("style", "")) if isinstance(ancestor, Tag) else None
        if match:
            weight = match.group(1)
            return weight == "bold" or (weight.isdigit() and int(weight) >= MIN_BOLD_FONT_WEIGHT)
        if isinstance(ancestor, Tag) and ancestor.name in ("b", "strong"):
            return True
    return False


def _is_italic(string: NavigableString) -> bool:
    """Italic if the nearest ancestor that sets a font-style sets italic (or is <i>/<em>)."""
    for ancestor in string.parents:
        match = FONT_STYLE_PATTERN.search(ancestor.get("style", "")) if isinstance(ancestor, Tag) else None
        if match:
            return match.group(1) != "normal"
        if isinstance(ancestor, Tag) and ancestor.name in ("i", "em"):
            return True
    return False

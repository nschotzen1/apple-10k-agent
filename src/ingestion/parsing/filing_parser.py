"""Turn an HTML filing's raw bytes into an ordered list of blocks with page labels."""

import logging
import warnings
from collections import Counter
from collections.abc import Iterator

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from ingestion.parsing.decoding import decode_filing
from ingestion.parsing.filing_block import Block, BlockKind, ParsedFiling
from ingestion.parsing.html_text import all_visible_text_is, clean_text, is_bold, is_italic
from ingestion.parsing.pages import page_label_problems, split_into_pages
from ingestion.parsing.tables import HeaderSource, TableHeader, read_table

logger = logging.getLogger(__name__)

# Tags that hold a paragraph or table of their own. An element containing
# any of these is a container to look through, not a block.
BLOCK_TAGS = ["div", "p", "table"]



class _TableTracker:
    """What the table reader needs to know about the blocks before a table."""

    def __init__(self) -> None:
        # Header of the last block if that block was a table, else None: a
        # header is only handed to the table directly after it.
        self.previous_header: TableHeader | None = None
        self.header_sources: Counter[HeaderSource] = Counter()
        self.pages_without_header: list[str | None] = []


def parse_filing(raw_bytes: bytes) -> ParsedFiling:
    decoded = decode_filing(raw_bytes)
    document = prepare_document(decoded.text)

    pages = split_into_pages(document)
    for problem in page_label_problems(pages):
        logger.warning(problem)

    table_tracker = _TableTracker()
    blocks = [
        block
        for page in pages
        for element in page.elements
        for block in _blocks_from(element, page.label, table_tracker)
    ]
    _log_table_summary(table_tracker)
    return ParsedFiling(
        blocks=blocks,
        encoding=decoded.encoding,
        has_undecodable_characters=decoded.has_undecodable_characters,
    )


def prepare_document(html_text: str) -> BeautifulSoup:
    """The document as the parser reads it: only what a reader sees, with
    line breaks as spaces. Public so tests can check tables on the same view."""
    document = load_document(html_text)
    _remove_hidden_elements(document)
    _replace_line_breaks_with_spaces(document)
    return document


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
    # Text is joined without separators (see html_text.clean_text), so a <br> would
    # otherwise glue words together: "September 26,<br>2026" -> "26,2026".
    for line_break in document.find_all("br"):
        line_break.replace_with(" ")


def _is_hidden_style(style: str | None) -> bool:
    return style is not None and "display:none" in style.replace(" ", "").lower()


def _blocks_from(element: Tag, page_label: str | None, table_tracker: _TableTracker) -> Iterator[Block]:
    # Known limit: text sitting directly in a container, next to nested
    # divs, is skipped. Not seen in Apple's filing.
    if element.name == "table":
        reading = read_table(element, table_tracker.previous_header)
        if reading.text:
            table_tracker.previous_header = reading.header
            table_tracker.header_sources[reading.header_source] += 1
            if reading.header_source == HeaderSource.NONE:
                table_tracker.pages_without_header.append(page_label)
            yield Block(kind=BlockKind.TABLE, text=reading.text, page_label=page_label)
    elif element.find(BLOCK_TAGS):
        for child in element.find_all(recursive=False):
            yield from _blocks_from(child, page_label, table_tracker)
    else:
        text = clean_text(element)
        if text:
            table_tracker.previous_header = None
            kind = BlockKind.HEADING if all_visible_text_is(element, is_bold) else BlockKind.PARAGRAPH
            all_italic = all_visible_text_is(element, is_italic)
            yield Block(kind=kind, text=text, page_label=page_label, is_italic=all_italic)


def _log_table_summary(table_tracker: _TableTracker) -> None:
    # Tables without a header keep plain rows; naming their pages makes the
    # ones the header rules missed easy to find.
    counts = table_tracker.header_sources
    pages = ", ".join(str(page) for page in table_tracker.pages_without_header)
    logger.info(
        "Tables: %d with a header, %d inherited, %d without (pages: %s)",
        counts[HeaderSource.OWN],
        counts[HeaderSource.INHERITED],
        counts[HeaderSource.NONE],
        pages,
    )

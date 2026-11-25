"""Split a filing into printed pages and read each page's printed number.

Page labels are text, not int, so formats like "F-1" or "ii" can be added to
PAGE_LABEL_PATTERN later without changing any types.
"""

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

# A footer is a whole line that is either a bare number ("63") or ends with
# "| number" ("Apple Inc. | 2026 Form 10-K | 63"). Requiring the "|" (or
# nothing else on the line) keeps lines like "See Note 5" from matching.
PAGE_LABEL_PATTERN = re.compile(r"^(?:.*\|\s*)?(\d+)$")

# Footers are one short line; a longer line ending in a number is body text.
MAX_FOOTER_LENGTH = 80


@dataclass(frozen=True)
class Page:
    # None when the page has no printed number (cover, table of contents, or
    # a filing without footers); citations then fall back to the section.
    label: str | None
    elements: list[Tag]


def split_into_pages(document: BeautifulSoup) -> list[Page]:
    # Known limit: only the body's direct children are checked for page
    # breaks. True for Apple's filing; a filer that nests breaks deeper would
    # get fewer, longer pages.
    pages: list[Page] = []
    current_elements: list[Tag] = []
    for element in document.body.find_all(recursive=False):
        if _starts_new_page(element) and current_elements:
            pages.append(_finish_page(current_elements))
            current_elements = []
        current_elements.append(element)
        if _ends_page(element):
            pages.append(_finish_page(current_elements))
            current_elements = []
    if _has_text(current_elements):
        pages.append(_finish_page(current_elements))
    return pages


def page_label_problems(pages: list[Page]) -> list[str]:
    """Describe labels that don't go up by one; empty means the numbering is consistent.

    Returned rather than raised: a numbering slip should be visible, not
    block indexing of an otherwise usable filing.
    """
    # int() is safe because PAGE_LABEL_PATTERN only yields digits; adding
    # "F-1" or roman labels means comparing within each prefix here too.
    problems = []
    previous_label = None
    for page in pages:
        if page.label is None:
            continue
        if previous_label is not None and int(page.label) != int(previous_label) + 1:
            problems.append(f"Page label {page.label} follows {previous_label}; expected {int(previous_label) + 1}.")
        previous_label = page.label
    return problems


def _starts_new_page(element: Tag) -> bool:
    return _has_page_break_style(element, "page-break-before")


def _ends_page(element: Tag) -> bool:
    return _has_page_break_style(element, "page-break-after")


def _has_page_break_style(element: Tag, css_property: str) -> bool:
    style = element.get("style", "").replace(" ", "").lower()
    return f"{css_property}:always" in style


def _finish_page(elements: list[Tag]) -> Page:
    """Find the footer (the last line with text), take its label and drop it from the content."""
    text_elements = [element for element in elements if _text_of(element)]
    if not text_elements:
        return Page(label=None, elements=elements)
    footer = _innermost_footer_line(text_elements[-1])
    label = _page_label(_text_of(footer))
    if label is None:
        return Page(label=None, elements=elements)
    # extract() removes a footer nested inside a wrapper; the filter removes
    # one that is itself a top-level element of the page.
    footer.extract()
    return Page(label=label, elements=[element for element in elements if element is not footer])


def _innermost_footer_line(last_element: Tag) -> Tag:
    """The smallest div/p at the end of last_element that is a footer line on its own.

    Some filers wrap body text and the footer in one element; removing the
    whole wrapper would lose the body text. Only div/p are stepped into:
    an inline span can hold part of a line ("Apple | <span>1</span>").
    """
    footer = last_element
    while True:
        line_children = [child for child in footer.find_all(["div", "p"], recursive=False) if _text_of(child)]
        if not line_children or _page_label(_text_of(line_children[-1])) is None:
            return footer
        footer = line_children[-1]


def _page_label(line: str) -> str | None:
    if len(line) > MAX_FOOTER_LENGTH:
        return None
    match = PAGE_LABEL_PATTERN.match(line)
    return match.group(1) if match else None


def _has_text(elements: list[Tag]) -> bool:
    return any(_text_of(element) for element in elements)


def _text_of(element: Tag) -> str:
    return element.get_text(" ", strip=True)

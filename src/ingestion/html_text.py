"""Visible text of an HTML element and its styling, as the filing shows it."""

import re
from collections.abc import Callable

from bs4 import NavigableString, Tag

WHITESPACE_RUN = re.compile(r"\s+")

# CSS font-weight 600 and above renders as bold.
MIN_BOLD_FONT_WEIGHT = 600

FONT_WEIGHT_PATTERN = re.compile(r"font-weight:\s*(\d+|bold|normal)")
FONT_STYLE_PATTERN = re.compile(r"font-style:\s*(italic|oblique|normal)")


def clean_text(element: Tag) -> str:
    # No separator between strings: SEC filings split runs of one word across
    # spans, so adding spaces would break words apart.
    return WHITESPACE_RUN.sub(" ", element.get_text()).strip()


def all_visible_text_is(element: Tag, is_styled: Callable[[NavigableString], bool]) -> bool:
    # All, not any: a bold or italic lead-in ("Products:") does not make a
    # paragraph a heading.
    visible_strings = [string for string in element.find_all(string=True) if string.strip()]
    return bool(visible_strings) and all(is_styled(string) for string in visible_strings)


def is_bold(string: NavigableString) -> bool:
    """Bold if the nearest ancestor that sets a font-weight sets a bold one."""
    for ancestor in string.parents:
        match = FONT_WEIGHT_PATTERN.search(ancestor.get("style", "")) if isinstance(ancestor, Tag) else None
        if match:
            weight = match.group(1)
            return weight == "bold" or (weight.isdigit() and int(weight) >= MIN_BOLD_FONT_WEIGHT)
        if isinstance(ancestor, Tag) and ancestor.name in ("b", "strong"):
            return True
    return False


def is_italic(string: NavigableString) -> bool:
    """Italic if the nearest ancestor that sets a font-style sets italic (or is <i>/<em>)."""
    for ancestor in string.parents:
        match = FONT_STYLE_PATTERN.search(ancestor.get("style", "")) if isinstance(ancestor, Tag) else None
        if match:
            return match.group(1) != "normal"
        if isinstance(ancestor, Tag) and ancestor.name in ("i", "em"):
            return True
    return False

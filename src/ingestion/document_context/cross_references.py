"""Find where a passage points elsewhere in the filing ("see Note 8", "Part I, Item 1A").

Bonus 4. The filing's references are plain text (it has no in-body
links), so they are found by pattern and resolved to an Item, and where
possible a subsection, that exists in this filing. Resolving at indexing
means the agent is told exactly what to read, instead of guessing a title.
"""

import re
from dataclasses import dataclass

# Notes are always part of the financial statements, Item 8.
NOTES_ITEM = "8"

NOTE_PATTERN = re.compile(r"\bNote\s+(\d+)\b")
# "Part II, Item 8" or "Item 8 of this Form 10-K". A bare "Item 8" is not
# taken: without either marker it may be part of a title or another document.
ITEM_PATTERN = re.compile(
    r"Part\s+(?:IV|III|II|I),\s+Item\s+(\d+[A-C]?)\b|\bItem\s+(\d+[A-C]?)(?=\s+of\s+this\s+Form\s+10-K)"
)
# "... Item 7 (or Note 8) of the Company’s Annual Report on Form 10-K for the fiscal
# year ended September 27, 2025": last year's filing, not this one.
PRIOR_REPORT_PATTERN = re.compile(r"\s+of\s+the\s+Company[’']s\s+Annual\s+Report\s+on\s+Form\s+10-K\s+for\s+the\s+fiscal\s+year")
HEADING_PATTERN = re.compile(r"(?:\s+of\s+this\s+Form\s+10-K)?\s+under\s+the\s+heading\s+“([^”]+)”")


@dataclass(frozen=True)
class CrossReference:
    item: str
    # None when the reference names a whole Item, or a heading that is the
    # Item's own name ("Risk Factors").
    subsection: str | None


def find_cross_references(
    text: str, subsections_by_item: dict[str, list[str]], own_item: str | None, own_subsection: str | None
) -> list[CrossReference]:
    """References in text that resolve to this filing, in reading order,
    without repeats or pointers back to where the text itself is."""
    found: list[tuple[int, CrossReference]] = []
    for match in NOTE_PATTERN.finditer(text):
        note = _note_title(match.group(1), subsections_by_item.get(NOTES_ITEM, []))
        if note and not PRIOR_REPORT_PATTERN.match(text[match.end():]):
            found.append((match.start(), CrossReference(NOTES_ITEM, note)))
    for match in ITEM_PATTERN.finditer(text):
        item = match.group(1) or match.group(2)
        following_text = text[match.end():]
        if item not in subsections_by_item or PRIOR_REPORT_PATTERN.match(following_text):
            continue
        found.append((match.start(), CrossReference(item, _heading_subsection(following_text, subsections_by_item[item]))))

    references = []
    for _, reference in sorted(found, key=lambda position_and_reference: position_and_reference[0]):
        points_back = reference.item == own_item and reference.subsection in (None, own_subsection)
        if reference not in references and not points_back:
            references.append(reference)
    return references


def _note_title(number: str, item_8_subsections: list[str]) -> str | None:
    # Titles read "Note 8 – Income Taxes"; the space stops "Note 1" matching "Note 14".
    return next((title for title in item_8_subsections if title.startswith(f"Note {number} ")), None)


def _heading_subsection(following_text: str, subsections: list[str]) -> str | None:
    match = HEADING_PATTERN.match(following_text)
    if not match:
        return None
    heading = match.group(1).rstrip(".,").lower()
    return next((title for title in subsections if title.lower() == heading), None)

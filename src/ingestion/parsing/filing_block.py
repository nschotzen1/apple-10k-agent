"""The parser's output: a filing as an ordered list of labelled blocks.

Chunking, embedding and storage all start from these types, so a future PDF
parser only has to produce a ParsedFiling to plug in.
"""

from dataclasses import dataclass
from enum import Enum


class BlockKind(Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    # For tables: a markdown table when a header was found, else one line
    # per row with cells joined by " | " (see tables.py).
    text: str
    # Printed page number as text ("63"), or None on unnumbered pages.
    page_label: str | None
    # True when all of the block's text is italic. A hint, not a rule: in
    # Apple's Item 1A it separates individual risks (bold italic) from risk
    # categories (bold); heading_classifier decides what it means.
    is_italic: bool = False
    # The 10-K Item heading the block falls under, e.g. "Item 1A. Risk
    # Factors". Filled in by sections.label_sections after parsing.
    section: str | None = None
    # The unit inside the section a citation should name: one risk factor in
    # Item 1A, one MD&A heading in Item 7, one Note or statement in Item 8.
    # Filled in by subsections.label_subsections; None elsewhere.
    subsection: str | None = None
    # Item 1A only: the category title the risk falls under, e.g. "Business
    # Risks", so risks can be listed grouped by category.
    risk_category: str | None = None


@dataclass(frozen=True)
class ParsedFiling:
    blocks: list[Block]
    encoding: str
    has_undecodable_characters: bool

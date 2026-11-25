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
    # For tables: one line per row, cells joined by " | ".
    text: str
    # Printed page number as text ("63"), or None on unnumbered pages.
    page_label: str | None
    # The 10-K Item heading the block falls under, e.g. "Item 1A. Risk
    # Factors". Filled in by sections.label_sections after parsing.
    section: str | None = None


@dataclass(frozen=True)
class ParsedFiling:
    blocks: list[Block]
    encoding: str
    has_undecodable_characters: bool

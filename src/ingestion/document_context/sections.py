"""Label each block with the 10-K section (Item) it belongs to.

Only HEADING blocks can start a section. That is what skips the table of
contents: it is one TABLE block, so its "Item 1A." rows never match.
"""

import re
from dataclasses import replace

from ingestion.parsing.filing_block import Block, BlockKind

# The cover page, table of contents and introduction come before "Item 1".
# They get a name rather than None because the cover holds citable facts
# (shares outstanding, market value).
FRONT_MATTER_SECTION = "Cover page and front matter"

# "Item 1A. Risk Factors": the Item number, an optional letter, then a period.
# Case-insensitive because other filers write "ITEM 1A.".
ITEM_HEADING_PATTERN = re.compile(r"^item\s+(\d+[a-z]?)\.", re.IGNORECASE)

# "PART II" is a divider between Items, not content of the Item before it.
PART_HEADING_PATTERN = re.compile(r"^part\s+[ivx]+$", re.IGNORECASE)

# Signatures follow the last Item but are not part of it.
SIGNATURES_HEADING = "SIGNATURES"


def label_sections(blocks: list[Block]) -> list[Block]:
    current_section: str | None = FRONT_MATTER_SECTION
    labelled_blocks = []
    for block in blocks:
        if block.kind == BlockKind.HEADING:
            if ITEM_HEADING_PATTERN.match(block.text) or block.text.upper() == SIGNATURES_HEADING:
                current_section = block.text
            elif PART_HEADING_PATTERN.match(block.text):
                current_section = None
        labelled_blocks.append(replace(block, section=current_section))
    return labelled_blocks


def item_number(section: str | None) -> str | None:
    """The Item number, e.g. "1A" for "Item 1A. Risk Factors"; None for front matter or signatures.

    Callers filter and follow cross-references ("Part I, Item 1A") by this
    number rather than by the exact Item title.
    """
    match = ITEM_HEADING_PATTERN.match(section) if section else None
    return match.group(1).upper() if match else None

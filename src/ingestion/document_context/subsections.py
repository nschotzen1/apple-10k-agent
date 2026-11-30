"""Label each block with the unit inside its section that a citation should name.

Also records, in Item 1A, the risk category each block falls under.

Each Item has its own rule for which headings start a subsection, because
their headings mean different things: in Item 1A a heading may be a whole
risk or just a category title; in Item 8 most headings are inner headings
of a Note. Items without a rule get no subsection.
"""

import re
from dataclasses import replace
from enum import Enum

from ingestion.parsing.filing_block import Block, BlockKind
from ingestion.document_context.heading_classifier import HeadingRole
from ingestion.document_context.sections import item_number

# Item 8's top-level units: the five financial statements ("CONSOLIDATED
# BALANCE SHEETS"), the Notes ("Note 8 – Income Taxes"), and the auditor's
# reports, which would otherwise be filed under the last Note.
FINANCIAL_STATEMENTS_UNIT_PATTERN = re.compile(
    r"^(consolidated\s+(statements?|balance\s+sheets?)\b|note\s+\d+\s*[–\-]|report\s+of\s+independent)",
    re.IGNORECASE,
)


class SubsectionChange(Enum):
    START = "start"  # this heading begins a new subsection
    END = "end"  # this heading closes the current one without opening another
    KEEP = "keep"  # an inner heading: the current subsection continues


def label_subsections(blocks: list[Block], heading_roles: dict[int, HeadingRole]) -> list[Block]:
    """heading_roles: Item 1A heading roles by block index (heading_classifier.classify_risk_headings)."""
    labelled_blocks = []
    current_section = None
    current_subsection = None
    current_risk_category = None
    for index, block in enumerate(blocks):
        if block.section != current_section:
            current_section = block.section
            current_subsection = None
            current_risk_category = None
        if block.kind == BlockKind.HEADING:
            if heading_roles.get(index) == HeadingRole.RISK_CATEGORY:
                current_risk_category = block.text
            change = _subsection_change(block, heading_roles.get(index))
            next_unit_title = _title_of_unit_starting_right_after(blocks, index, heading_roles)
            if change == SubsectionChange.KEEP and block.text != block.section and next_unit_title:
                # A heading stacked above a unit's title introduces that unit:
                # "Apple Inc." opens each statement page, above the statement's title.
                current_subsection = next_unit_title
            elif change == SubsectionChange.START:
                current_subsection = block.text
            elif change == SubsectionChange.END:
                current_subsection = None
        labelled_blocks.append(
            replace(block, subsection=current_subsection, risk_category=current_risk_category)
        )
    return labelled_blocks


def _title_of_unit_starting_right_after(blocks: list[Block], index: int, heading_roles: dict[int, HeadingRole]) -> str | None:
    """The title of the subsection that starts within the run of headings right
    after this one ("Apple Inc." > "Notes to ..." > "Note 1 – ..."), or None."""
    for next_index in range(index + 1, len(blocks)):
        next_block = blocks[next_index]
        if next_block.kind != BlockKind.HEADING or next_block.section != blocks[index].section:
            return None
        change = _subsection_change(next_block, heading_roles.get(next_index))
        if change == SubsectionChange.START:
            return next_block.text
        if change == SubsectionChange.END:
            return None
    return None


def _subsection_change(heading: Block, risk_heading_role: HeadingRole | None) -> SubsectionChange:
    if heading.text == heading.section:
        return SubsectionChange.KEEP  # the Item's own title
    heading_item = item_number(heading.section)
    if heading_item == "1A":
        # A category title ends the previous risk; it is not a risk itself.
        return SubsectionChange.START if risk_heading_role == HeadingRole.RISK_FACTOR else SubsectionChange.END
    if heading_item == "7":
        return SubsectionChange.START
    if heading_item == "8":
        is_unit_title = FINANCIAL_STATEMENTS_UNIT_PATTERN.match(heading.text)
        return SubsectionChange.START if is_unit_title else SubsectionChange.KEEP
    return SubsectionChange.KEEP

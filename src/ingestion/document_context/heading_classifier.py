"""Decide whether each Item 1A heading is a risk category or an individual risk factor.

Query 1 ("top 3 risk factors") depends on this: counting a category title
as a risk gives a wrong answer. Two rules propose an answer; when they
disagree the sentence rule decides and the heading is logged, so a filing
that breaks the rules is noticed.
"""

import logging
import re
from enum import Enum

from ingestion.parsing.filing_block import Block, BlockKind

logger = logging.getLogger(__name__)


class HeadingRole(Enum):
    RISK_CATEGORY = "risk_category"
    RISK_FACTOR = "individual_risk_factor"


RISK_FACTORS_SECTION_PATTERN = re.compile(r"^item\s+1a\.", re.IGNORECASE)


def classify_risk_headings(blocks: list[Block]) -> dict[int, HeadingRole]:
    """Map the index of each Item 1A heading block to its role.

    Blocks must already carry sections (sections.label_sections).
    """
    return {index: _decide_role(block) for index, block in enumerate(blocks) if _is_risk_section_heading(block)}


def _is_risk_section_heading(block: Block) -> bool:
    in_item_1a = block.section is not None and RISK_FACTORS_SECTION_PATTERN.match(block.section)
    is_item_title = RISK_FACTORS_SECTION_PATTERN.match(block.text)
    return block.kind == BlockKind.HEADING and bool(in_item_1a) and not is_item_title


def _decide_role(block: Block) -> HeadingRole:
    # Rule 1, formatting: Apple sets individual risks in italic. Rule 2,
    # content: a risk factor heading is a full sentence ending in ".", a
    # category is a short title. Rule 2 wins a tie because it reflects what
    # the heading is, while italic is one filer's formatting habit.
    italic_rule = HeadingRole.RISK_FACTOR if block.is_italic else HeadingRole.RISK_CATEGORY
    sentence_rule = HeadingRole.RISK_FACTOR if block.text.endswith(".") else HeadingRole.RISK_CATEGORY
    if italic_rule != sentence_rule:
        logger.warning("Heading rules disagree on %r; using the sentence rule: %s.", block.text, sentence_rule.value)
    return sentence_rule

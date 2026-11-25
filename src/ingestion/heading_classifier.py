"""Decide whether each Item 1A heading is a risk category, an individual risk factor, or neither.

Query 1 ("top 3 risk factors") depends on this: counting a category title
as a risk gives a wrong answer. Two rules propose an answer; Jev, when
available, checks every heading in one call. Every disagreement is logged.
"""

import logging
import re
from enum import Enum

from ingestion.filing_block import Block, BlockKind
from llm_clients.jev_client import ChoiceAnswer, ChoiceQuestion, JevClient, JevUnavailableError

logger = logging.getLogger(__name__)


class HeadingRole(Enum):
    # Values double as Jev's option names, so answers map straight back.
    RISK_CATEGORY = "risk_category"
    RISK_FACTOR = "individual_risk_factor"
    OTHER = "other_heading"


JEV_OPTIONS = {
    HeadingRole.RISK_CATEGORY.value: "A short title that groups the risk factors listed after it (for example 'Business Risks').",
    HeadingRole.RISK_FACTOR.value: "The heading of one specific risk factor, usually a full sentence describing that risk.",
    HeadingRole.OTHER.value: "Any other heading, such as an introduction or a heading that is not part of the risk list.",
}

RISK_FACTORS_SECTION_PATTERN = re.compile(r"^item\s+1a\.", re.IGNORECASE)

# Enough of the following paragraph to show whether a heading opens one
# risk's discussion or a group of risks; more only adds billed tokens.
FOLLOWING_TEXT_LENGTH = 200


def classify_risk_headings(
    blocks: list[Block], jev_client: JevClient | None, min_confidence_to_override_rules: float
) -> dict[int, HeadingRole]:
    """Map the index of each Item 1A heading block to its role.

    Blocks must already carry sections (sections.label_sections). With no
    jev_client the rules decide alone.
    """
    heading_indexes = [index for index, block in enumerate(blocks) if _is_risk_section_heading(block)]
    if not heading_indexes:
        return {}
    jev_answers = _ask_jev(blocks, heading_indexes, jev_client) if jev_client else {}
    return {
        index: _decide_role(blocks[index], jev_answers.get(index), min_confidence_to_override_rules)
        for index in heading_indexes
    }


def _is_risk_section_heading(block: Block) -> bool:
    in_item_1a = block.section is not None and RISK_FACTORS_SECTION_PATTERN.match(block.section)
    is_item_title = RISK_FACTORS_SECTION_PATTERN.match(block.text)
    return block.kind == BlockKind.HEADING and bool(in_item_1a) and not is_item_title


def _decide_role(block: Block, jev_answer: ChoiceAnswer | None, min_confidence_to_override_rules: float) -> HeadingRole:
    # Rule 1, formatting: Apple sets individual risks in italic. Rule 2,
    # content: a risk factor heading is a full sentence ending in ".", a
    # category is a short title. Rule 2 wins a tie because it reflects what
    # the heading is, while italic is one filer's formatting habit.
    italic_rule = HeadingRole.RISK_FACTOR if block.is_italic else HeadingRole.RISK_CATEGORY
    sentence_rule = HeadingRole.RISK_FACTOR if block.text.endswith(".") else HeadingRole.RISK_CATEGORY
    rules_agree = italic_rule == sentence_rule

    if jev_answer is None:
        if not rules_agree:
            logger.warning("Heading rules disagree on %r; using the sentence rule: %s.", block.text, sentence_rule.value)
        return sentence_rule

    jev_role = HeadingRole(jev_answer.choice)
    if not rules_agree:
        # The threshold protects a confident rule answer; here there is none.
        logger.warning(
            "Heading rules disagree on %r; Jev decided %s (confidence %.2f).",
            block.text, jev_role.value, jev_answer.confidence,
        )
        return jev_role
    if jev_role == sentence_rule:
        return jev_role
    if jev_answer.confidence >= min_confidence_to_override_rules:
        logger.warning(
            "Jev overrides the rules on %r: %s instead of %s (confidence %.2f).",
            block.text, jev_role.value, sentence_rule.value, jev_answer.confidence,
        )
        return jev_role
    logger.warning(
        "Jev disagrees on %r (%s, confidence %.2f, below %.2f); keeping the rules' %s.",
        block.text, jev_role.value, jev_answer.confidence, min_confidence_to_override_rules, sentence_rule.value,
    )
    return sentence_rule


def _ask_jev(blocks: list[Block], heading_indexes: list[int], jev_client: JevClient) -> dict[int, ChoiceAnswer]:
    """One Jev call for all headings; empty if Jev is unavailable (the rules then decide)."""
    # Explicit ids: Jev reads wording literally, and "heading 1" in an
    # unnumbered list was answered as the first heading in testing.
    index_by_id = {f"h{position}": index for position, index in enumerate(heading_indexes, start=1)}
    state = {
        "document_section": blocks[heading_indexes[0]].section,
        "headings_in_order": [
            {
                "id": heading_id,
                "text": blocks[index].text,
                "page": blocks[index].page_label,
                "text_that_follows": _following_text(blocks, index),
            }
            for heading_id, index in index_by_id.items()
        ],
    }
    questions = {
        heading_id: ChoiceQuestion(
            instructions=f"In `state`, what kind of heading is the one with id '{heading_id}' in headings_in_order?",
            options=JEV_OPTIONS,
        )
        for heading_id in index_by_id
    }
    try:
        answers = jev_client.choose(state, questions)
    except JevUnavailableError as error:
        logger.warning("Jev unavailable (%s); heading roles come from the rules only.", error)
        return {}
    return {index_by_id[heading_id]: answer for heading_id, answer in answers.items()}


def _following_text(blocks: list[Block], index: int) -> str:
    next_index = index + 1
    return blocks[next_index].text[:FOLLOWING_TEXT_LENGTH] if next_index < len(blocks) else ""

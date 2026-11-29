from pathlib import Path

import pytest

from ingestion.chunking.chunker import chunk_blocks
from ingestion.parsing.filing_block import Block, BlockKind
from ingestion.chunking.filing_chunk import Chunk
from ingestion.parsing.filing_parser import parse_filing
from ingestion.document_context.heading_classifier import classify_risk_headings
from ingestion.document_context.sections import label_sections
from ingestion.document_context.subsections import label_subsections
from vector_db.embeddings import EmbeddingModel

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
RISK_FACTORS = "Item 1A. Risk Factors"
FIRST_THREE_RISK_HEADINGS = [
    "The Company’s operations and performance depend significantly on global and regional economic conditions.",
    "The Company’s business can be impacted by political events, trade and other international disputes, "
    "geopolitical tensions, conflict, terrorism, natural disasters, public health issues, industrial accidents "
    "and other business interruptions.",
    "Global markets for the Company’s products and services are highly competitive and subject to rapid "
    "technological change, and the Company may be unable to compete effectively in these markets.",
]


def count_words(text: str) -> int:
    """A stand-in token counter for small examples: one token per word."""
    return len(text.split())


@pytest.fixture(scope="module")
def embedding_model() -> EmbeddingModel:
    return EmbeddingModel("BAAI/bge-small-en-v1.5")


@pytest.fixture(scope="module")
def real_blocks() -> list[Block]:
    blocks = label_sections(parse_filing(FILING_PATH.read_bytes()).blocks)
    return label_subsections(blocks, classify_risk_headings(blocks))


@pytest.fixture(scope="module")
def real_chunks(real_blocks, embedding_model) -> list[Chunk]:
    return chunk_blocks(real_blocks, embedding_model.count_tokens, embedding_model.max_tokens)


def block(text: str, section: str = "Item 7. MD&A", subsection: str | None = "Gross Margin", **fields) -> Block:
    fields.setdefault("kind", BlockKind.PARAGRAPH)
    fields.setdefault("page_label", "1")
    return Block(text=text, section=section, subsection=subsection, **fields)


def words(count: int, word: str = "word") -> str:
    return " ".join([word] * count)


# --- Real filing ---


def test_every_real_chunk_fits_the_embedding_model(real_chunks, embedding_model):
    oversize = [chunk.text[:80] for chunk in real_chunks if embedding_model.count_tokens(chunk.text) > embedding_model.max_tokens]

    assert oversize == []


def test_no_real_block_text_is_lost(real_blocks, real_chunks):
    # Blocks with no section are only the "PART I-IV" dividers, dropped on purpose.
    all_chunk_text = "\n".join(chunk.text for chunk in real_chunks)
    missing = [block.text[:60] for block in real_blocks if block.section and block.text[:60] not in all_chunk_text]

    assert missing == []


def test_first_three_risk_factors_listed_in_filing_order(real_chunks):
    risk_starts = sorted(
        (chunk for chunk in real_chunks if chunk.section == RISK_FACTORS and chunk.subsection and chunk.part == 1),
        key=lambda chunk: chunk.position,
    )

    assert len(risk_starts) == 28
    assert [chunk.subsection for chunk in risk_starts[:3]] == FIRST_THREE_RISK_HEADINGS


def test_risk_factor_chunk_carries_labels_and_a_readable_prefix(real_chunks):
    first_risk = next(chunk for chunk in real_chunks if chunk.subsection == FIRST_THREE_RISK_HEADINGS[0])

    assert first_risk.risk_category == "Macroeconomic and Industry Risks"
    assert first_risk.page_first == "6"
    assert first_risk.text.startswith(
        f"{RISK_FACTORS} > Macroeconomic and Industry Risks > {FIRST_THREE_RISK_HEADINGS[0]}"
    )


def test_income_statement_is_its_own_table_chunk(real_chunks):
    income_statement = next(
        chunk for chunk in real_chunks if chunk.is_table and "Research and development | 45,765" in chunk.text
    )

    assert income_statement.subsection == "CONSOLIDATED STATEMENTS OF OPERATIONS"
    assert income_statement.page_first == "32"


def test_split_cash_flow_table_repeats_its_header_in_every_part(real_chunks):
    cash_flow_parts = [chunk for chunk in real_chunks if chunk.is_table and chunk.subsection == "CONSOLIDATED STATEMENTS OF CASH FLOWS"]

    assert len(cash_flow_parts) >= 2
    for part in cash_flow_parts:
        assert (
            "|  | Years Ended September 26, 2026 | Years Ended September 27, 2025 | Years Ended September 28, 2024 |\n"
            "|---|---|---|---|"
        ) in part.text


def test_positions_number_the_chunks_in_filing_order(real_chunks):
    assert [chunk.position for chunk in real_chunks] == list(range(len(real_chunks)))


# --- Small hand-written examples (one "token" per word) ---


def test_short_subsection_is_one_chunk_with_its_prefix():
    chunks = chunk_blocks([block("Margin rose."), block("Mix helped.")], count_words, max_tokens=50)

    assert len(chunks) == 1
    assert chunks[0].text == "Item 7. MD&A > Gross Margin\nMargin rose.\nMix helped."
    assert (chunks[0].part, chunks[0].parts_total) == (1, 1)


def test_long_subsection_splits_at_paragraph_boundaries_with_part_numbers():
    blocks = [block(words(20, "first")), block(words(20, "second"))]

    chunks = chunk_blocks(blocks, count_words, max_tokens=35)

    assert len(chunks) == 2
    assert chunks[0].text.endswith(words(20, "first"))
    assert chunks[1].text.startswith("Item 7. MD&A > Gross Margin (part 2 of 2)\n")
    assert [(chunk.part, chunk.parts_total) for chunk in chunks] == [(1, 2), (2, 2)]


def test_paragraph_longer_than_the_limit_splits_at_sentences():
    long_paragraph = f"{words(15, 'alpha')}. {words(15, 'beta')}."

    chunks = chunk_blocks([block(long_paragraph)], count_words, max_tokens=25)

    assert len(chunks) == 2
    assert chunks[0].text.endswith(f"{words(15, 'alpha')}.")


def test_sentence_longer_than_the_limit_splits_by_words_so_nothing_exceeds_it():
    chunks = chunk_blocks([block(words(100))], count_words, max_tokens=25)

    assert all(count_words(chunk.text) <= 25 for chunk in chunks)
    assert sum(chunk.text.count("word") for chunk in chunks) == 100


def test_table_is_a_separate_chunk_between_text_chunks():
    blocks = [block("Before."), block("A | 1\nB | 2", kind=BlockKind.TABLE), block("After.")]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert [(chunk.is_table, chunk.text.splitlines()[-1]) for chunk in chunks] == [
        (False, "Before."),
        (True, "B | 2"),
        (False, "After."),
    ]


def test_split_table_repeats_its_first_two_rows():
    rows = ["Years Ended", "2026 | 2025"] + [f"Row {number} | {number}" for number in range(10)]
    table = block("\n".join(rows), kind=BlockKind.TABLE)

    chunks = chunk_blocks([table], count_words, max_tokens=30)

    assert len(chunks) >= 2
    assert all("Years Ended\n2026 | 2025" in chunk.text for chunk in chunks)
    assert all(count_words(chunk.text) <= 30 for chunk in chunks)


def test_blocks_without_subsection_group_by_section():
    blocks = [
        block("Business one.", section="Item 1. Business", subsection=None),
        block("Business two.", section="Item 1. Business", subsection=None),
        block("Legal one.", section="Item 3. Legal Proceedings", subsection=None),
    ]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert [chunk.text for chunk in chunks] == [
        "Item 1. Business\nBusiness one.\nBusiness two.",
        "Item 3. Legal Proceedings\nLegal one.",
    ]


def test_headings_already_in_the_prefix_are_not_repeated_in_the_body():
    blocks = [
        block("Item 1A. Risk Factors", section=RISK_FACTORS, subsection=None, kind=BlockKind.HEADING),
        block("Business Risks", section=RISK_FACTORS, subsection=None, risk_category="Business Risks", kind=BlockKind.HEADING),
        block("Risk A.", section=RISK_FACTORS, subsection="Risk A.", risk_category="Business Risks", kind=BlockKind.HEADING),
        block("Details.", section=RISK_FACTORS, subsection="Risk A.", risk_category="Business Risks"),
    ]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert [chunk.text for chunk in chunks] == ["Item 1A. Risk Factors > Business Risks > Risk A.\nDetails."]


def test_chunk_records_first_and_last_page():
    blocks = [block("On six.", page_label="6"), block("On seven.", page_label="7")]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert (chunks[0].page_first, chunks[0].page_last) == ("6", "7")


def test_item_with_only_its_title_still_gets_a_chunk():
    title = "Item 6. [Reserved]"
    blocks = [block(title, section=title, subsection=None, kind=BlockKind.HEADING)]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert [chunk.text for chunk in chunks] == [f"{title}\n{title}"]


def test_real_income_statement_chunk_states_its_units(real_chunks):
    income_statement = next(
        chunk for chunk in real_chunks if chunk.is_table and "Research and development | 45,765" in chunk.text
    )

    assert "(In millions, except number of shares" in income_statement.text


def test_every_real_chunk_has_a_section(real_chunks):
    assert all(chunk.section for chunk in real_chunks)


def test_units_line_before_a_table_moves_into_the_table_chunk():
    blocks = [
        block("Margin rose on mix."),
        block("(In millions)"),
        block("Products | 1\nServices | 2", kind=BlockKind.TABLE),
    ]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert chunks[0].text.endswith("Margin rose on mix.")
    assert chunks[1].text.endswith("(In millions)\nProducts | 1\nServices | 2")


def test_intro_line_ending_in_colon_and_heading_before_a_table_are_captions():
    blocks = [
        block("Other Current Liabilities", kind=BlockKind.HEADING),
        block("Liabilities were as follows (in millions):"),
        block("Taxes | 5", kind=BlockKind.TABLE),
    ]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert len(chunks) == 1
    assert chunks[0].text.endswith("Other Current Liabilities\nLiabilities were as follows (in millions):\nTaxes | 5")


def test_ordinary_paragraph_before_a_table_is_not_a_caption():
    blocks = [block("Sales rose strongly this year."), block("A | 1", kind=BlockKind.TABLE)]

    chunks = chunk_blocks(blocks, count_words, max_tokens=50)

    assert chunks[0].text.endswith("Sales rose strongly this year.")
    assert chunks[1].text.endswith("\nA | 1")


def test_split_table_repeats_its_caption_in_every_part():
    rows = ["Years Ended", "2026 | 2025"] + [f"Row {number} | {number}" for number in range(10)]
    blocks = [block("(In millions)"), block("\n".join(rows), kind=BlockKind.TABLE)]

    chunks = chunk_blocks(blocks, count_words, max_tokens=32)

    assert len(chunks) >= 2
    assert all("(In millions)\nYears Ended\n2026 | 2025" in chunk.text for chunk in chunks)


def test_part_divider_without_a_section_gets_no_chunk():
    blocks = [block("PART II", section=None, subsection=None, kind=BlockKind.HEADING)]

    assert chunk_blocks(blocks, count_words, max_tokens=50) == []

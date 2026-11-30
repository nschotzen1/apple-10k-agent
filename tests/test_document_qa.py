from datetime import date

import pytest

from ingestion.chunking.filing_chunk import Chunk
from ingestion.document_context.cross_references import CrossReference
from ingestion.document_context.sections import item_number
from ingestion.parsing.filing_metadata import FilingMetadata
from tools.document_qa import ListSubsections, ReadSubsection, Search10k
from vector_db.vector_store import ChunkFilter, StoredChunk

APPLE_2026 = FilingMetadata(
    company="Apple Inc.",
    cik="0000320193",
    ticker="AAPL",
    fiscal_year=2026,
    form_type="10-K",
    period_end=date(2026, 9, 26),
    accession_number=None,
)
RISK_FACTORS = "Item 1A. Risk Factors"
MD_AND_A = "Item 7. MD&A"
FIRST_RISK = "The Company’s operations and performance depend significantly on global and regional economic conditions."


def chunk(
    position: int,
    body: str,
    section: str = RISK_FACTORS,
    subsection: str | None = FIRST_RISK,
    risk_category: str | None = "Macroeconomic and Industry Risks",
    part: int = 1,
    parts_total: int = 1,
    pages: tuple[str | None, str | None] = ("6", "6"),
    is_table: bool = False,
    references: tuple[CrossReference, ...] = (),
) -> Chunk:
    # Real chunk text starts with a label prefix line; the tools replace it
    # with a citation line.
    prefix = " > ".join(label for label in [section, risk_category, subsection] if label)
    return Chunk(
        text=f"{prefix}\n{body}",
        section=section,
        subsection=subsection,
        risk_category=risk_category,
        is_table=is_table,
        part=part,
        parts_total=parts_total,
        position=position,
        page_first=pages[0],
        page_last=pages[1],
        references=references,
    )


class FakeVectorStore:
    """Returns the given chunks filtered like the real store, and records each filter."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.filters: list[ChunkFilter] = []

    def search(self, question: str, chunk_filter: ChunkFilter, limit: int) -> list[StoredChunk]:
        self.filters.append(chunk_filter)
        return [StoredChunk(c, APPLE_2026, score=0.8) for c in self._matching(chunk_filter)][:limit]

    def list_chunks(self, chunk_filter: ChunkFilter) -> list[StoredChunk]:
        self.filters.append(chunk_filter)
        return [StoredChunk(c, APPLE_2026, score=None) for c in self._matching(chunk_filter)]

    def _matching(self, chunk_filter: ChunkFilter) -> list[Chunk]:
        return [
            c
            for c in self.chunks
            if (chunk_filter.item is None or item_number(c.section) == chunk_filter.item)
            and (chunk_filter.subsection is None or c.subsection == chunk_filter.subsection)
            and (not chunk_filter.first_part_only or c.part == 1)
            and (not chunk_filter.subsections_only or c.subsection is not None)
        ]


SECOND_RISK = "The Company’s business can be impacted by political events."
SAMPLE_CHUNKS = [
    chunk(0, "Item 1A introduction text.", subsection=None, risk_category=None),
    chunk(1, "Demand depends on economic conditions.", part=1, parts_total=2),
    chunk(2, "Adverse conditions reduce sales.", part=2, parts_total=2, pages=("6", "7")),
    chunk(3, "Political events disrupt supply.", subsection=SECOND_RISK, pages=("7", "7")),
    chunk(
        4,
        "2026 | 2025\nTotal gross margin percentage | 48.8 | % | 46.9 | %",
        section=MD_AND_A,
        subsection="Gross Margin",
        risk_category=None,
        pages=("27", "27"),
        is_table=True,
    ),
]


@pytest.fixture
def store() -> FakeVectorStore:
    return FakeVectorStore(SAMPLE_CHUNKS)


# --- search_10k ---


def test_search_results_start_with_a_citation_line(store):
    result = Search10k(store).run({"query": "gross margin percentage", "item": "7"})

    assert not result.is_error
    assert result.content.startswith("[1] Apple Inc. 10-K FY2026, Item 7. MD&A > Gross Margin, p. 27 (table)\n2026 | 2025\n")


def test_search_shows_a_page_range_and_part_numbers(store):
    result = Search10k(store).run({"query": "economic conditions", "item": "1A"})

    assert f"{RISK_FACTORS} > Macroeconomic and Industry Risks > {FIRST_RISK}, pp. 6-7 (part 2 of 2)" in result.content


def test_search_accepts_item_written_as_the_model_might(store):
    Search10k(store).run({"query": "risks", "item": "Item 1a"})

    assert store.filters[-1].item == "1A"


def test_search_without_item_searches_the_whole_filing(store):
    Search10k(store).run({"query": "risks"})

    assert store.filters[-1] == ChunkFilter()


def test_search_with_no_results_says_so_rather_than_returning_nothing(store):
    result = Search10k(store).run({"query": "anything", "item": "9B"})

    assert not result.is_error
    assert "No passages found in Item 9B" in result.content


def test_chunk_without_a_printed_page_is_cited_by_section_only():
    no_page = chunk(0, "Cover text.", section="Cover page and front matter", subsection=None, risk_category=None, pages=(None, None))

    result = Search10k(FakeVectorStore([no_page])).run({"query": "cover"})

    assert result.content.startswith("[1] Apple Inc. 10-K FY2026, Cover page and front matter (no printed page)\n")


# --- list_10k_subsections ---


def test_list_gives_each_subsection_once_in_filing_order_with_page_and_category(store):
    result = ListSubsections(store).run({"item": "1A"})

    assert result.content == (
        f"Item 1A. Risk Factors: 2 subsections, in filing order (the filing does not rank them).\n"
        f"1. {FIRST_RISK} (p. 6; category: Macroeconomic and Industry Risks)\n"
        f"2. {SECOND_RISK} (p. 7; category: Macroeconomic and Industry Risks)"
    )


def test_list_for_an_item_without_subsections_points_to_search(store):
    result = ListSubsections(store).run({"item": "9B"})

    assert not result.is_error
    assert "search_10k" in result.content


# --- read_10k_subsection ---


def test_read_returns_every_part_of_a_subsection_in_order(store):
    result = ReadSubsection(store).run({"item": "1A", "subsection": FIRST_RISK})

    assert result.content == (
        f"Apple Inc. 10-K FY2026, {RISK_FACTORS} > Macroeconomic and Industry Risks > {FIRST_RISK}, pp. 6-7\n"
        "Demand depends on economic conditions.\n"
        "Adverse conditions reduce sales."
    )


def test_read_accepts_a_unique_start_of_the_title(store):
    # Risk-factor titles are whole sentences; the model may shorten one.
    result = ReadSubsection(store).run({"item": "1A", "subsection": "the company’s business can be impacted"})

    assert "Political events disrupt supply." in result.content


def test_read_with_an_unknown_title_is_an_error_naming_the_list_tool(store):
    result = ReadSubsection(store).run({"item": "1A", "subsection": "Cybersecurity"})

    assert result.is_error
    assert "list_10k_subsections" in result.content


def test_every_document_tool_has_a_description_and_strict_schema(store):
    for tool in [Search10k(store), ListSubsections(store), ReadSubsection(store)]:
        assert tool.description
        assert tool.input_schema["additionalProperties"] is False


def test_read_matches_a_title_typed_with_a_straight_apostrophe(store):
    # The filing uses ’ (U+2019); a model may type '.
    result = ReadSubsection(store).run({"item": "1A", "subsection": "The Company's business can be impacted by political events."})

    assert not result.is_error


def test_item_that_is_not_an_item_number_is_an_error(store):
    result = Search10k(store).run({"query": "risks", "item": "Risk Factors"})

    assert result.is_error
    assert '"1A"' in result.content


def test_a_subsection_with_several_tables_is_listed_once():
    # Each table under a heading is its own unit with its own part 1.
    text = chunk(0, "Gross margin rose.", section=MD_AND_A, subsection="Gross Margin", risk_category=None)
    first_table = chunk(1, "2026 | 2025", section=MD_AND_A, subsection="Gross Margin", risk_category=None, is_table=True)
    second_table = chunk(2, "48.8 | 46.9", section=MD_AND_A, subsection="Gross Margin", risk_category=None, is_table=True)
    store = FakeVectorStore([text, first_table, second_table])

    listed = ListSubsections(store).run({"item": "7"}).content

    assert listed.count("Gross Margin") == 1
    assert "1 subsections" in listed
    assert not ReadSubsection(store).run({"item": "7", "subsection": "gross"}).is_error


def test_page_range_with_one_unprinted_end_cites_the_known_page():
    starts_on_page_6 = chunk(0, "Text.", pages=("6", None))
    ends_on_page_7 = chunk(1, "Text.", subsection=SECOND_RISK, pages=(None, "7"))
    store = FakeVectorStore([starts_on_page_6, ends_on_page_7])

    result = Search10k(store).run({"query": "q"}).content

    assert f"{FIRST_RISK}, from p. 6\n" in result
    assert f"{SECOND_RISK}, to p. 7\n" in result
    assert "None" not in result


GROSS_MARGIN_REFERENCES = (CrossReference("1A", None), CrossReference("8", "Note 8 – Income Taxes"))


def test_search_result_says_where_a_passage_refers_to():
    referring = chunk(0, "Margins face pressure, as discussed in Part I, Item 1A.", references=GROSS_MARGIN_REFERENCES)

    result = Search10k(FakeVectorStore([referring])).run({"query": "q"}).content

    assert "\nRefers to: Item 1A; Item 8, Note 8 – Income Taxes" in result


def test_reading_a_subsection_lists_its_references_once_at_the_end():
    parts = [
        chunk(0, "Part one.", part=1, parts_total=2, references=GROSS_MARGIN_REFERENCES[:1]),
        chunk(1, "Part two.", part=2, parts_total=2, references=GROSS_MARGIN_REFERENCES),
    ]

    result = ReadSubsection(FakeVectorStore(parts)).run({"item": "1A", "subsection": FIRST_RISK}).content

    assert result.count("Refers to:") == 1
    assert result.endswith("Refers to: Item 1A; Item 8, Note 8 – Income Taxes")


def test_item_sent_as_a_number_is_read_like_the_same_text(store):
    # The model has sent 8 rather than "8"; it means the same Item.
    result = Search10k(store).run({"query": "gross margin", "item": 7})

    assert not result.is_error
    assert store.filters[-1].item == "7"


def test_note_1_reads_note_1_not_notes_10_and_up():
    # "Note 1" is also the start of "Note 10"; a match must end at a word boundary.
    financial_statements = "Item 8. Financial Statements and Supplementary Data"
    notes = FakeVectorStore([
        chunk(0, "Basis of presentation.", section=financial_statements, subsection="Note 1 – Summary of Significant Accounting Policies", risk_category=None),
        chunk(1, "Commitments.", section=financial_statements, subsection="Note 10 – Commitments, Contingencies and Supply Concentrations", risk_category=None),
    ])

    result = ReadSubsection(notes).run({"item": "8", "subsection": "Note 1"})

    assert not result.is_error
    assert "Basis of presentation." in result.content

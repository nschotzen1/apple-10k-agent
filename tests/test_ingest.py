from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from ingest import IngestionSummary, ingest_filing, main
from ingestion.document_context.cross_references import CrossReference
from tools.document_qa import ListSubsections, Search10k
from vector_db.embeddings import EmbeddingModel
from vector_db.qdrant_db_client import QdrantDbClient
from vector_db.vector_store import ChunkFilter

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"

# In-memory Qdrant ignores payload indexes and says so; the server uses them.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect in the local Qdrant")


@pytest.fixture(scope="module")
def embedding_model() -> EmbeddingModel:
    return EmbeddingModel("BAAI/bge-small-en-v1.5")


ACCESSION_NUMBER = "0000320193-26-000026"


@pytest.fixture(scope="module")
def ingested(embedding_model) -> tuple[IngestionSummary, QdrantDbClient]:
    # Ingested once for the module: embedding the whole filing takes ~20 s.
    store = QdrantDbClient(QdrantClient(":memory:"), embedding_model)
    summary = ingest_filing(
        FILING_PATH.read_bytes(),
        store,
        embedding_model,
        accession_number=ACCESSION_NUMBER,
    )
    return summary, store


def test_real_filing_is_stored_with_its_risk_factors_listable(ingested):
    summary, store = ingested

    risk_factors = store.list_chunks(ChunkFilter(item="1A", first_part_only=True, subsections_only=True))
    assert summary.metadata.company == "Apple Inc."
    assert summary.chunk_count == len(store.list_chunks(ChunkFilter()))
    assert len(risk_factors) == 28
    assert risk_factors[0].chunk.subsection.startswith("The Company’s operations and performance depend")


def test_summary_counts_table_chunks(ingested):
    summary, store = ingested

    stored_tables = [stored for stored in store.list_chunks(ChunkFilter()) if stored.chunk.is_table]
    assert summary.table_chunk_count == len(stored_tables) > 0


def test_accession_number_reaches_the_stored_chunks(ingested):
    _, store = ingested

    assert store.list_chunks(ChunkFilter())[0].metadata.accession_number == ACCESSION_NUMBER


def test_missing_filing_path_stops_with_a_clear_message(tmp_path):
    missing_path = tmp_path / "no_such_filing.htm"

    with pytest.raises(SystemExit, match="no_such_filing.htm"):
        main([str(missing_path)])


def test_real_subsection_listings_name_each_unit_once(ingested):
    # Ground truth: 28 risk factors, 11 MD&A topics, 20 statements/Notes/reports.
    _, store = ingested
    list_subsections = ListSubsections(store)

    assert "28 subsections" in list_subsections.run({"item": "1A"}).content
    assert "11 subsections" in list_subsections.run({"item": "7"}).content
    assert "20 subsections" in list_subsections.run({"item": "8"}).content


def test_real_passages_point_where_the_filing_says(ingested):
    _, store = ingested
    chunks = [stored.chunk for stored in store.list_chunks(ChunkFilter(item="7"))]

    def references_of(subsection: str):
        return {reference for chunk in chunks if chunk.subsection == subsection for reference in chunk.references}

    # p. 27: "as discussed in Part I, Item 1A ... under the heading “Risk Factors.”"
    assert CrossReference("1A", None) in references_of("Gross Margin")
    # "(refer to Note 8, “Income Taxes” ...)"
    assert CrossReference("8", "Note 8 – Income Taxes") in references_of("Provision for Income Taxes")


# Entity relationships ("revenue by region, products by segment") live in
# tables. Kept together as markdown rows under their column headers, the
# right table is found for each question below; these guard that claim
# from the README's design questions.
@pytest.mark.parametrize(
    ("question", "row_label"),
    [
        ("net sales by region Greater China", "Greater China"),
        ("iPhone net sales by product", "iPhone"),
        ("Services net sales by category", "Services"),
        ("operating income by reportable segment", "Americas"),
        ("Japan net sales change from last year", "Japan"),
        ("Mac and iPad net sales 2026", "iPad"),
    ],
)
def test_breakdown_questions_find_the_table_holding_that_row(ingested, question, row_label):
    _, store = ingested

    passages = Search10k(store).run({"query": question}).content.split("\n[")

    tables_with_row = [p for p in passages if "|---|" in p and f"| {row_label}" in p]
    assert tables_with_row, f"no table with a {row_label!r} row among the results for {question!r}"

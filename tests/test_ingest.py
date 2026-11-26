import logging
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from config import HeadingValidationSettings
from ingestion.cross_references import CrossReference
from ingest import IngestionSummary, ingest_filing, jev_client_for, main
from llm_clients.jev_client import JevClient
from tools.document_qa import ListSubsections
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
        jev_client=None,
        min_confidence_to_override_rules=0.7,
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


def heading_settings(use_jev: bool) -> HeadingValidationSettings:
    return HeadingValidationSettings(use_jev=use_jev, jev_model="jev-1.14.0", min_confidence_to_override_rules=0.7)


def test_no_jev_client_when_jev_is_switched_off(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "a-key")

    assert jev_client_for(heading_settings(use_jev=False)) is None


def test_jev_switched_on_without_a_key_warns_and_uses_rules_only(monkeypatch, caplog):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    with caplog.at_level(logging.WARNING):
        client = jev_client_for(heading_settings(use_jev=True))

    assert client is None
    assert "TYPESAFE_API_KEY" in caplog.text


def test_jev_switched_on_with_a_key_gives_a_client(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "a-key")

    assert isinstance(jev_client_for(heading_settings(use_jev=True)), JevClient)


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

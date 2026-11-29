from dataclasses import replace
from datetime import date

import pytest
from qdrant_client import QdrantClient

from ingestion.document_context.cross_references import CrossReference
from ingestion.chunking.filing_chunk import Chunk
from ingestion.parsing.filing_metadata import FilingMetadata
from vector_db.embeddings import EmbeddingModel
from vector_db.qdrant_db_client import QdrantDbClient
from vector_db.vector_store import ChunkFilter

APPLE_2026 = FilingMetadata(
    company="Apple Inc.",
    cik="0000320193",
    ticker="AAPL",
    fiscal_year=2026,
    form_type="10-K",
    period_end=date(2026, 9, 26),
    accession_number=None,
)
APPLE_2025 = FilingMetadata(
    company="Apple Inc.",
    cik="0000320193",
    ticker="AAPL",
    fiscal_year=2025,
    form_type="10-K",
    period_end=date(2025, 9, 27),
    accession_number=None,
)
# In-memory Qdrant ignores payload indexes and says so; the server uses them.
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect in the local Qdrant")

RISK_FACTORS = "Item 1A. Risk Factors"
MD_AND_A = "Item 7. MD&A"


def chunk(position: int, text: str, section: str = RISK_FACTORS, subsection: str | None = None, part: int = 1) -> Chunk:
    return Chunk(
        text=text,
        section=section,
        subsection=subsection,
        risk_category=None,
        is_table=False,
        part=part,
        parts_total=1 if part == 1 else part,
        position=position,
        page_first="6",
        page_last="6",
    )


SAMPLE_CHUNKS = [
    chunk(0, "Global economic conditions affect demand.", subsection="Economic conditions"),
    chunk(1, "Competitors use aggressive pricing.", subsection="Competition"),
    chunk(2, "Competition also pressures margins.", subsection="Competition", part=2),
    chunk(3, "Gross margin rose on product mix and tariff refunds.", section=MD_AND_A, subsection="Gross Margin"),
]


@pytest.fixture(scope="module")
def embedding_model() -> EmbeddingModel:
    return EmbeddingModel("BAAI/bge-small-en-v1.5")


@pytest.fixture
def store(embedding_model) -> QdrantDbClient:
    # Qdrant's in-memory mode supports filters, ordering and search, so these
    # tests need no running database.
    vector_store = QdrantDbClient(QdrantClient(":memory:"), embedding_model)
    vector_store.add(SAMPLE_CHUNKS, APPLE_2026)
    return vector_store


def test_listing_returns_a_sections_chunks_in_filing_order_with_labels(store):
    listed = store.list_chunks(ChunkFilter(item="1A"))

    assert [stored.chunk for stored in listed] == SAMPLE_CHUNKS[:3]
    assert all(stored.metadata == APPLE_2026 for stored in listed)


def test_first_parts_only_lists_each_unit_once(store):
    listed = store.list_chunks(ChunkFilter(item="1A", first_part_only=True))

    assert [stored.chunk.subsection for stored in listed] == ["Economic conditions", "Competition"]


def test_subsections_only_leaves_out_an_items_introduction(store):
    introduction = chunk(10, "Item 1A introduction: the risks below are not ranked.")
    store.add(SAMPLE_CHUNKS + [introduction], APPLE_2026)

    listed = store.list_chunks(ChunkFilter(item="1A", first_part_only=True, subsections_only=True))

    assert [stored.chunk.subsection for stored in listed] == ["Economic conditions", "Competition"]


def test_listing_one_subsection_gives_all_its_parts(store):
    listed = store.list_chunks(ChunkFilter(item="1A", subsection="Competition"))

    assert [stored.chunk.part for stored in listed] == [1, 2]


def test_search_ranks_the_closest_meaning_first(store):
    results = store.search("What reasons explain the change in gross margin?", ChunkFilter(), limit=2)

    assert results[0].chunk.subsection == "Gross Margin"
    assert results[0].score > results[1].score


def test_search_only_returns_chunks_matching_the_filter(store):
    results = store.search("What reasons explain the change in gross margin?", ChunkFilter(item="1A"), limit=10)

    assert results
    assert all(stored.chunk.section == RISK_FACTORS for stored in results)


def test_filings_are_kept_apart_by_their_metadata(store):
    store.add([chunk(0, "An older risk.", subsection="Old")], APPLE_2025)

    listed_2025 = store.list_chunks(ChunkFilter(fiscal_year=2025))
    listed_2026 = store.list_chunks(ChunkFilter(fiscal_year=2026, item="1A"))

    assert [stored.chunk.subsection for stored in listed_2025] == ["Old"]
    assert len(listed_2026) == 3


def test_adding_the_same_filing_again_replaces_rather_than_duplicates(store):
    store.add(SAMPLE_CHUNKS, APPLE_2026)

    assert len(store.list_chunks(ChunkFilter(fiscal_year=2026))) == len(SAMPLE_CHUNKS)


def test_adding_a_filing_again_with_fewer_chunks_leaves_no_stale_ones(store):
    # A chunker change can shrink the chunk count; old high positions must go.
    store.add(SAMPLE_CHUNKS[:2], APPLE_2026)

    assert [stored.chunk for stored in store.list_chunks(ChunkFilter(fiscal_year=2026))] == SAMPLE_CHUNKS[:2]


def test_adding_a_filing_leaves_other_filings_untouched(store):
    store.add([chunk(0, "An older risk.", subsection="Old")], APPLE_2025)
    store.add(SAMPLE_CHUNKS, APPLE_2026)

    assert len(store.list_chunks(ChunkFilter(fiscal_year=2025))) == 1


def test_collection_is_named_after_the_embedding_model(store):
    # A different model makes vectors that cannot be compared with these, so
    # it must never write into the same collection.
    assert store.collection_name == "filings__bge-small-en-v1.5"


def qdrant_server_is_running() -> bool:
    try:
        QdrantClient(url=QDRANT_URL, timeout=2).get_collections()
        return True
    except Exception:
        return False


QDRANT_URL = "http://localhost:6333"


@pytest.mark.skipif(not qdrant_server_is_running(), reason="needs Qdrant from docker compose")
def test_real_server_lists_in_filing_order_and_searches(embedding_model):
    # A separate collection prefix: writing samples into the real collection
    # would overwrite Apple's chunks, which share these ids.
    server = QdrantClient(url=QDRANT_URL)
    store = QdrantDbClient(server, embedding_model, collection_prefix="test_filings")
    try:
        store.add(SAMPLE_CHUNKS, APPLE_2026)

        listed = store.list_chunks(ChunkFilter(item="1A", first_part_only=True, subsections_only=True))
        results = store.search("What reasons explain the change in gross margin?", ChunkFilter(), limit=1)

        assert [stored.chunk.subsection for stored in listed] == ["Economic conditions", "Competition"]
        assert results[0].chunk.subsection == "Gross Margin"
    finally:
        server.delete_collection(store.collection_name)


def test_collection_prefix_keeps_test_data_out_of_the_real_collection(embedding_model):
    store = QdrantDbClient(QdrantClient(":memory:"), embedding_model, collection_prefix="test_filings")

    assert store.collection_name == "test_filings__bge-small-en-v1.5"


class FailingEmbeddingModel:
    """Same name and size as the real model, but embedding fails (e.g. out of memory)."""

    def __init__(self, real_model: EmbeddingModel):
        self.model_name = real_model.model_name
        self.vector_size = real_model.vector_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise MemoryError("embedding failed")


def test_failed_reingest_keeps_the_previous_chunks(embedding_model):
    qdrant = QdrantClient(":memory:")
    QdrantDbClient(qdrant, embedding_model).add(SAMPLE_CHUNKS, APPLE_2026)
    failing_store = QdrantDbClient(qdrant, FailingEmbeddingModel(embedding_model))

    with pytest.raises(MemoryError):
        failing_store.add(SAMPLE_CHUNKS[:1], APPLE_2026)

    assert len(failing_store.list_chunks(ChunkFilter())) == len(SAMPLE_CHUNKS)


def test_listing_that_hits_the_limit_warns_that_it_is_truncated(store, monkeypatch, caplog):
    monkeypatch.setattr("vector_db.qdrant_db_client.MAX_LISTED_CHUNKS", 2)

    listed = store.list_chunks(ChunkFilter())

    assert len(listed) == 2
    assert "truncated" in caplog.text


def test_cross_references_come_back_from_the_store(embedding_model):
    referring = replace(SAMPLE_CHUNKS[3], references=(CrossReference("1A", None), CrossReference("8", "Note 8 – Income Taxes")))
    store = QdrantDbClient(QdrantClient(":memory:"), embedding_model)
    store.add([referring], APPLE_2026)

    [stored] = store.list_chunks(ChunkFilter())

    assert stored.chunk.references == (CrossReference("1A", None), CrossReference("8", "Note 8 – Income Taxes"))

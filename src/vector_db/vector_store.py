"""What the rest of the code can ask of the vector database, independent of Qdrant.

Ingestion adds chunks; the document_qa tool searches and lists them. Only
qdrant_db_client.py knows how Qdrant does it, so changing databases means
one new class with these methods.
"""

from dataclasses import dataclass
from typing import Protocol

from ingestion.chunking.filing_chunk import Chunk
from ingestion.parsing.filing_metadata import FilingMetadata


@dataclass(frozen=True)
class ChunkFilter:
    """Which chunks to consider; fields left as None do not filter."""

    cik: str | None = None
    fiscal_year: int | None = None
    form_type: str | None = None
    # Item number ("1A", "7"), not the full title, so callers and
    # cross-references ("Part I, Item 1A") need not know the exact wording.
    item: str | None = None
    subsection: str | None = None
    # Part 1 of each chunking unit only. A subsection with text and tables is
    # several units, so callers listing subsections still deduplicate titles.
    first_part_only: bool = False
    # Leave out chunks outside any subsection, such as an Item's introduction;
    # with item="1A" and first_part_only this lists exactly the risk factors.
    subsections_only: bool = False


@dataclass(frozen=True)
class StoredChunk:
    chunk: Chunk
    metadata: FilingMetadata
    # Similarity to the question (higher is closer); None in plain listings.
    score: float | None


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], metadata: FilingMetadata) -> None:
        """Store a filing's chunks; adding the same filing again replaces them."""

    def search(self, question: str, chunk_filter: ChunkFilter, limit: int) -> list[StoredChunk]:
        """The chunks closest in meaning to the question, closest first."""

    def list_chunks(self, chunk_filter: ChunkFilter) -> list[StoredChunk]:
        """All matching chunks in filing order, with no similarity ranking."""

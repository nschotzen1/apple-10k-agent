"""Index one 10-K into the vector database. Run once per filing, before chatting.

    docker compose up -d
    python src/ingest.py data/apple_10k_2026.htm

Steps run in a fixed order (each needs the one before):
parse -> sections -> classify headings -> subsections -> chunk -> cross-references
-> embed and store.
"""

import argparse
import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from config import load_settings_or_exit
from ingestion.chunking.chunker import chunk_blocks
from ingestion.chunking.filing_chunk import Chunk
from ingestion.document_context.cross_references import find_cross_references
from ingestion.document_context.heading_classifier import classify_risk_headings
from ingestion.document_context.sections import item_number, label_sections
from ingestion.document_context.subsections import label_subsections
from ingestion.parsing.filing_metadata import FilingMetadata, read_filing_metadata
from ingestion.parsing.filing_parser import parse_filing
from vector_db.connection import VectorStoreSetupError, connect_vector_store
from vector_db.embeddings import EmbeddingModel
from vector_db.vector_store import VectorStore


@dataclass(frozen=True)
class IngestionSummary:
    metadata: FilingMetadata
    chunk_count: int
    table_chunk_count: int


def ingest_filing(
    raw_bytes: bytes,
    vector_store: VectorStore,
    embedding_model: EmbeddingModel,
    accession_number: str | None = None,
) -> IngestionSummary:
    # The chunker needs the embedding model to measure chunks in its tokens;
    # the store uses the same model to embed them.
    metadata = read_filing_metadata(raw_bytes, accession_number)
    blocks = label_sections(parse_filing(raw_bytes).blocks)
    heading_roles = classify_risk_headings(blocks)
    blocks = label_subsections(blocks, heading_roles)
    chunks = _with_cross_references(chunk_blocks(blocks, embedding_model.count_tokens, embedding_model.max_tokens))
    vector_store.add(chunks, metadata)
    return IngestionSummary(
        metadata=metadata,
        chunk_count=len(chunks),
        table_chunk_count=sum(1 for chunk in chunks if chunk.is_table),
    )


def _with_cross_references(chunks: list[Chunk]) -> list[Chunk]:
    # References resolve against the titles that exist in this filing, so
    # every chunk must be labelled before any reference is resolved.
    subsections_by_item: dict[str, list[str]] = {}
    for chunk in chunks:
        item = item_number(chunk.section)
        if item:
            titles = subsections_by_item.setdefault(item, [])
            if chunk.subsection and chunk.subsection not in titles:
                titles.append(chunk.subsection)
    return [
        replace(
            chunk,
            references=tuple(
                find_cross_references(chunk.text, subsections_by_item, item_number(chunk.section), chunk.subsection)
            ),
        )
        for chunk in chunks
    ]


def main(argv: list[str]) -> None:
    arguments = _parse_arguments(argv)
    if not arguments.filing_path.exists():
        sys.exit(f"No filing at {arguments.filing_path}.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings_or_exit()
    try:
        vector_store, embedding_model = connect_vector_store(settings.vector_db.qdrant_url, settings.embedding.model)
    except VectorStoreSetupError as error:
        sys.exit(f"Setup problem: {error}")

    summary = ingest_filing(
        arguments.filing_path.read_bytes(),
        vector_store,
        embedding_model,
        arguments.accession_number,
    )
    metadata = summary.metadata
    print(
        f"Stored {metadata.company} {metadata.form_type} FY{metadata.fiscal_year}: "
        f"{summary.chunk_count} chunks ({summary.table_chunk_count} tables) "
        f"in collection {vector_store.collection_name}."
    )


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Index a 10-K filing into the vector database.")
    parser.add_argument("filing_path", type=Path, help="The filing's .htm file, as downloaded from EDGAR.")
    parser.add_argument(
        "--accession-number",
        help="The SEC's id for this filing (e.g. 0000320193-26-000026). Optional: it is not inside the document.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(sys.argv[1:])

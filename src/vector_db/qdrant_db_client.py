"""The VectorStore implemented with Qdrant. The only module that imports qdrant_client.

Each chunk is one Qdrant point: an id, a named "dense" vector, and a payload
holding the chunk's text, labels and filing metadata. Naming the vector
leaves room for Phase 2's "bm25" sparse vector beside it.
"""

import logging
import uuid
from dataclasses import asdict
from datetime import date

from qdrant_client import QdrantClient, models

from ingestion.chunking.filing_chunk import Chunk
from ingestion.document_context.cross_references import CrossReference
from ingestion.document_context.sections import item_number
from ingestion.parsing.filing_metadata import FilingMetadata
from vector_db.embeddings import EmbeddingModel
from vector_db.vector_store import ChunkFilter, StoredChunk

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"

# Fixed namespace so the same filing and position always give the same id:
# re-ingesting overwrites points instead of duplicating them.
CHUNK_ID_NAMESPACE = uuid.UUID("6f1c3d2a-9b8e-4f5a-a1c7-2e4d6b8f0a13")

# Payload fields that filters use, with Qdrant's index type for each;
# indexes keep filtering fast and are required for ordering by position.
INDEXED_PAYLOAD_FIELDS = {
    "cik": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
    "form_type": models.PayloadSchemaType.KEYWORD,
    "item": models.PayloadSchemaType.KEYWORD,
    "subsection": models.PayloadSchemaType.KEYWORD,
    "part": models.PayloadSchemaType.INTEGER,
    "position": models.PayloadSchemaType.INTEGER,
}

# Upper bound for one listing. A 10-K has a few hundred chunks; a single
# Item has far fewer.
MAX_LISTED_CHUNKS = 1000

CHUNK_FIELDS = list(Chunk.__dataclass_fields__)
METADATA_FIELDS = list(FilingMetadata.__dataclass_fields__)


class QdrantDbClient:
    def __init__(self, qdrant: QdrantClient, embedding_model: EmbeddingModel, collection_prefix: str = "filings"):
        # Takes a ready QdrantClient: tests pass QdrantClient(":memory:"),
        # the app one connected to the Docker instance.
        self._qdrant = qdrant
        self._embedding_model = embedding_model
        # Named after the model: vectors from different models cannot be
        # compared, so they must never share a collection. The prefix keeps
        # test data out of the real collection on a shared server.
        self.collection_name = f"{collection_prefix}__{embedding_model.model_name.split('/')[-1]}"
        self._create_collection_if_missing()

    def add(self, chunks: list[Chunk], metadata: FilingMetadata) -> None:
        # Embed before touching the stored filing: embedding is the slow step
        # that can fail, and a failure must leave the old chunks in place.
        vectors = self._embedding_model.embed([chunk.text for chunk in chunks])
        # Then delete the old chunks: stable ids overwrite matching positions,
        # but a re-chunk with fewer chunks would leave the rest behind.
        same_filing = ChunkFilter(cik=metadata.cik, fiscal_year=metadata.fiscal_year, form_type=metadata.form_type)
        self._qdrant.delete(self.collection_name, points_selector=_qdrant_filter(same_filing))
        points = [
            models.PointStruct(
                id=_chunk_id(metadata, chunk),
                vector={DENSE_VECTOR_NAME: vector},
                payload=_payload(chunk, metadata),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self._qdrant.upsert(self.collection_name, points)

    def search(self, question: str, chunk_filter: ChunkFilter, limit: int) -> list[StoredChunk]:
        question_vector = self._embedding_model.embed([question])[0]
        response = self._qdrant.query_points(
            self.collection_name,
            query=question_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=_qdrant_filter(chunk_filter),
            limit=limit,
            with_payload=True,
        )
        return [_stored_chunk(point.payload, point.score) for point in response.points]

    def list_chunks(self, chunk_filter: ChunkFilter) -> list[StoredChunk]:
        points, next_page = self._qdrant.scroll(
            self.collection_name,
            scroll_filter=_qdrant_filter(chunk_filter),
            order_by="position",
            limit=MAX_LISTED_CHUNKS,
            with_payload=True,
        )
        # Not paginated: no single listing comes near the limit yet. A full
        # page counts as truncated too, since an ordered scroll may not
        # return a next-page offset.
        if next_page is not None or len(points) == MAX_LISTED_CHUNKS:
            logger.warning("Listing %s truncated at %d chunks.", chunk_filter, MAX_LISTED_CHUNKS)
        return [_stored_chunk(point.payload, score=None) for point in points]

    def _create_collection_if_missing(self) -> None:
        if self._qdrant.collection_exists(self.collection_name):
            return
        self._qdrant.create_collection(
            self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self._embedding_model.vector_size, distance=models.Distance.COSINE
                )
            },
        )
        for field, schema in INDEXED_PAYLOAD_FIELDS.items():
            self._qdrant.create_payload_index(self.collection_name, field, schema)


def _chunk_id(metadata: FilingMetadata, chunk: Chunk) -> str:
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, f"{metadata.cik}:{metadata.fiscal_year}:{metadata.form_type}:{chunk.position}"))


def _payload(chunk: Chunk, metadata: FilingMetadata) -> dict:
    filing_fields = asdict(metadata)
    filing_fields["period_end"] = metadata.period_end.isoformat()  # JSON has no date type
    return {**asdict(chunk), **filing_fields, "item": item_number(chunk.section)}


def _stored_chunk(payload: dict, score: float | None) -> StoredChunk:
    metadata_fields = {field: payload[field] for field in METADATA_FIELDS}
    metadata_fields["period_end"] = date.fromisoformat(metadata_fields["period_end"])
    chunk_fields = {field: payload[field] for field in CHUNK_FIELDS if field != "references"}
    # JSON stores the references as a list of dicts; an index built before
    # references existed has none.
    references = tuple(CrossReference(**reference) for reference in payload.get("references", []))
    return StoredChunk(
        chunk=Chunk(**chunk_fields, references=references),
        metadata=FilingMetadata(**metadata_fields),
        score=score,
    )


def _qdrant_filter(chunk_filter: ChunkFilter) -> models.Filter:
    exact_matches = {
        "cik": chunk_filter.cik,
        "fiscal_year": chunk_filter.fiscal_year,
        "form_type": chunk_filter.form_type,
        "item": chunk_filter.item,
        "subsection": chunk_filter.subsection,
        "part": 1 if chunk_filter.first_part_only else None,
    }
    conditions = [
        models.FieldCondition(key=field, match=models.MatchValue(value=value))
        for field, value in exact_matches.items()
        if value is not None
    ]
    excluded = [models.IsNullCondition(is_null=models.PayloadField(key="subsection"))] if chunk_filter.subsections_only else []
    return models.Filter(must=conditions, must_not=excluded)

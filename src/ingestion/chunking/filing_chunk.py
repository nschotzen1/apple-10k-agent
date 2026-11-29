"""The chunker's output: one searchable, citable piece of a filing."""

from dataclasses import dataclass

from ingestion.document_context.cross_references import CrossReference


@dataclass(frozen=True)
class Chunk:
    # Label prefix line ("Item 1A. Risk Factors > category > risk (part 2 of
    # 3)") then the body. This exact text is embedded and shown to the agent,
    # so even a split part says what it belongs to.
    text: str
    section: str | None
    subsection: str | None
    risk_category: str | None
    is_table: bool
    # A unit too long for the embedding model is split into parts; part 1 of
    # each risk factor is how risks are listed without duplicates.
    part: int
    parts_total: int
    # Order in the filing (0, 1, 2, ...): "first three risks" means sorting by
    # position, not by search score.
    position: int
    page_first: str | None
    page_last: str | None
    # Where the chunk's text points elsewhere in this filing ("see Note 8"),
    # resolved at indexing so the agent can read the target directly.
    references: tuple[CrossReference, ...] = ()

"""The agent's three tools for Apple's 10-K, all reading the vector store.

- search_10k: passages closest in meaning to a query, optionally in one Item.
- list_10k_subsections: an Item's subsection titles in filing order
  (e.g. the risk factors), without their text.
- read_10k_subsection: the full text of one subsection, every part.

Every passage starts with a citation line (filing, section path, page), so
the model can cite each claim exactly.
"""

import re

from ingestion.document_context.cross_references import CrossReference
from tools.tool import ToolResult, load_tool_description
from vector_db.vector_store import ChunkFilter, StoredChunk, VectorStore

# Six chunks of at most 512 tokens is ~3,000 tokens per search: enough to
# cover a topic's text and table, small enough to search several times.
SEARCH_RESULT_COUNT = 6

# "1A", "Item 1a", "item 7." -> the Item number the store filters on.
ITEM_PATTERN = re.compile(r"^(?:item\s*)?(\d+[a-z]?)\.?$", re.IGNORECASE)

ITEM_PROPERTY = {
    "type": "string",
    "description": 'Item number, e.g. "1A" (Risk Factors), "7" (MD&A), "8" (Financial Statements).',
}


class InvalidItemError(ValueError):
    pass


class Search10k:
    name = "search_10k"
    input_schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words."},
            "item": ITEM_PROPERTY,
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, vector_store: VectorStore):
        self.description = load_tool_description(self.name)
        self._vector_store = vector_store

    def run(self, tool_input: dict) -> ToolResult:
        try:
            item = _item_or_none(tool_input.get("item"))
        except InvalidItemError as error:
            return ToolResult(str(error), is_error=True)
        results = self._vector_store.search(tool_input["query"], ChunkFilter(item=item), SEARCH_RESULT_COUNT)
        if not results:
            # Not an error: "not in the filing" is a valid finding to report.
            return ToolResult(f"No passages found in Item {item}." if item else "No passages found.")
        passages = [
            f"[{rank}] {_citation(stored)}\n{_body(stored)}{_refers_to(stored.chunk.references)}"
            for rank, stored in enumerate(results, start=1)
        ]
        return ToolResult("\n\n".join(passages))


class ListSubsections:
    name = "list_10k_subsections"
    input_schema = {
        "type": "object",
        "properties": {"item": ITEM_PROPERTY},
        "required": ["item"],
        "additionalProperties": False,
    }

    def __init__(self, vector_store: VectorStore):
        self.description = load_tool_description(self.name)
        self._vector_store = vector_store

    def run(self, tool_input: dict) -> ToolResult:
        try:
            item = _item(tool_input["item"])
        except InvalidItemError as error:
            return ToolResult(str(error), is_error=True)
        first_parts = _first_parts_of_subsections(self._vector_store, item)
        if not first_parts:
            return ToolResult(f'Item {item} has no subsections; use search_10k with item "{item}" instead.')
        lines = [
            f"{first_parts[0].chunk.section}: {len(first_parts)} subsections, "
            "in filing order (the filing does not rank them)."
        ]
        for number, stored in enumerate(first_parts, start=1):
            details = f"p. {stored.chunk.page_first}" if stored.chunk.page_first else "no printed page"
            if stored.chunk.risk_category:
                details += f"; category: {stored.chunk.risk_category}"
            lines.append(f"{number}. {stored.chunk.subsection} ({details})")
        return ToolResult("\n".join(lines))


class ReadSubsection:
    name = "read_10k_subsection"
    input_schema = {
        "type": "object",
        "properties": {
            "item": ITEM_PROPERTY,
            "subsection": {"type": "string", "description": "The title as list_10k_subsections gives it."},
        },
        "required": ["item", "subsection"],
        "additionalProperties": False,
    }

    def __init__(self, vector_store: VectorStore):
        self.description = load_tool_description(self.name)
        self._vector_store = vector_store

    def run(self, tool_input: dict) -> ToolResult:
        try:
            item = _item(tool_input["item"])
        except InvalidItemError as error:
            return ToolResult(str(error), is_error=True)
        title = self._find_title(item, tool_input["subsection"])
        if title is None:
            return ToolResult(
                f"No single subsection of Item {item} matches {tool_input['subsection']!r}; "
                "call list_10k_subsections for the exact titles.",
                is_error=True,
            )
        parts = self._vector_store.list_chunks(ChunkFilter(item=item, subsection=title))
        first, last = parts[0], parts[-1]
        heading = f"{_filing_name(first)}, {_label_path(first)}{_pages(first.chunk.page_first, last.chunk.page_last)}"
        # Parts of one subsection often repeat a reference; list each once.
        references = tuple(dict.fromkeys(reference for part in parts for reference in part.chunk.references))
        return ToolResult("\n".join([heading] + [_body(part) for part in parts]) + _refers_to(references))

    def _find_title(self, item: str, requested: str) -> str | None:
        """The exact title, or the only title that starts with what was asked, up to a word's end."""
        titles = [stored.chunk.subsection for stored in _first_parts_of_subsections(self._vector_store, item)]
        if requested in titles:
            return requested
        wanted = _comparable(requested)
        matches = [title for title in titles if _starts_with_whole_words(_comparable(title), wanted)]
        return matches[0] if len(matches) == 1 else None


def _refers_to(references: tuple[CrossReference, ...]) -> str:
    """A closing line naming each target as read_10k_subsection takes it, or nothing."""
    if not references:
        return ""
    targets = [
        f"Item {reference.item}, {reference.subsection}" if reference.subsection else f"Item {reference.item}"
        for reference in references
    ]
    return "\nRefers to: " + "; ".join(targets)


def _first_parts_of_subsections(vector_store: VectorStore, item: str) -> list[StoredChunk]:
    """The first chunk of each subsection, in filing order.

    "Part 1" marks the start of a chunking unit, and a subsection with text
    and two tables is three units, so the same title can come back several
    times; keep the first.
    """
    first_parts = vector_store.list_chunks(ChunkFilter(item=item, first_part_only=True, subsections_only=True))
    seen_titles: set[str] = set()
    unique_first_parts = []
    for stored in first_parts:
        if stored.chunk.subsection not in seen_titles:
            seen_titles.add(stored.chunk.subsection)
            unique_first_parts.append(stored)
    return unique_first_parts


def _item_or_none(requested: str | int | None) -> str | None:
    return _item(requested) if requested else None


def _item(requested: str | int) -> str:
    # str(): the model has sent an Item as a number (8), meaning "8".
    match = ITEM_PATTERN.match(str(requested).strip())
    if not match:
        raise InvalidItemError(f'{requested!r} is not an Item number; use e.g. "1A" or "7".')
    return match.group(1).upper()


def _starts_with_whole_words(title: str, start: str) -> bool:
    # A word boundary after the start: "Note 1" must not match "Note 10".
    return title.startswith(start) and not title[len(start):len(start) + 1].isalnum()


def _comparable(text: str) -> str:
    # The filing writes ’ (U+2019) where a model may type '.
    return text.replace("’", "'").strip().lower()


def _citation(stored: StoredChunk) -> str:
    chunk = stored.chunk
    citation = f"{_filing_name(stored)}, {_label_path(stored)}{_pages(chunk.page_first, chunk.page_last)}"
    if chunk.is_table:
        citation += " (table)"
    if chunk.parts_total > 1:
        citation += f" (part {chunk.part} of {chunk.parts_total})"
    return citation


def _filing_name(stored: StoredChunk) -> str:
    metadata = stored.metadata
    return f"{metadata.company} {metadata.form_type} FY{metadata.fiscal_year}"


def _label_path(stored: StoredChunk) -> str:
    chunk = stored.chunk
    return " > ".join(label for label in [chunk.section, chunk.risk_category, chunk.subsection] if label)


def _pages(page_first: str | None, page_last: str | None) -> str:
    # Some pages carry no printed number; cite what is known rather than guess.
    if page_first is None and page_last is None:
        return " (no printed page)"
    if page_last is None:
        return f", from p. {page_first}"
    if page_first is None:
        return f", to p. {page_last}"
    if page_first == page_last:
        return f", p. {page_first}"
    return f", pp. {page_first}-{page_last}"


def _body(stored: StoredChunk) -> str:
    # The chunk's first line repeats its labels (kept for embedding); the
    # citation line already says them.
    return stored.chunk.text.split("\n", 1)[1]

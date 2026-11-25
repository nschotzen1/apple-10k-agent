"""Group labelled blocks into chunks that fit the embedding model.

One chunk per subsection (a risk factor, an MD&A topic, a Note) where there
is one; elsewhere consecutive paragraphs of a section are grouped. Every
table is a chunk of its own, with its caption (units line, intro line or
small heading just above it) moved in, so "45,765" never loses "in millions". Anything over the token limit is split at
paragraphs, then sentences, then words, so the limit is guaranteed: the
model would otherwise silently cut off the rest before embedding.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from ingestion.filing_block import Block, BlockKind
from ingestion.filing_chunk import Chunk

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# The widest part label we reserve room for before knowing how many parts a
# unit will have; real labels ("part 2 of 3") are never wider.
WIDEST_PART_LABEL = " (part 99 of 99)"

# In every oversized table of Apple's filing the first two rows are headings
# ("Years Ended" + the dates); each part of a split table repeats them so its
# columns still make sense. Proper header detection is Phase 2 (bonus 1).
TABLE_HEADER_ROW_COUNT = 2

# Captions are one short line ("(In millions)", "... as follows:"); a
# longer block is narrative and stays in the text chunk.
MAX_CAPTION_WORDS = 30


@dataclass(frozen=True)
class _Unit:
    """Blocks that belong in one chunk unless they are too long together.

    For a table unit: its caption blocks, then the table block last.
    """

    blocks: list[Block]
    is_table: bool


@dataclass(frozen=True)
class _Piece:
    text: str
    page_first: str | None
    page_last: str | None


def chunk_blocks(blocks: list[Block], count_tokens: Callable[[str], int], max_tokens: int) -> list[Chunk]:
    """count_tokens/max_tokens come from the embedding model (EmbeddingModel)."""
    chunks = []
    for unit in _group_into_units(blocks):
        labels = unit.blocks[0]
        widest_prefix = _prefix(labels) + WIDEST_PART_LABEL

        def fits(body: str) -> bool:
            return count_tokens(f"{widest_prefix}\n{body}") <= max_tokens

        bodies = _table_bodies(unit.blocks, fits) if unit.is_table else _text_bodies(unit.blocks, fits)
        for part_index, body in enumerate(bodies):
            part_label = f" (part {part_index + 1} of {len(bodies)})" if len(bodies) > 1 else ""
            chunks.append(
                Chunk(
                    text=f"{_prefix(labels)}{part_label}\n{body.text}",
                    section=labels.section,
                    subsection=labels.subsection,
                    risk_category=labels.risk_category,
                    is_table=unit.is_table,
                    part=part_index + 1,
                    parts_total=len(bodies),
                    position=len(chunks),
                    page_first=body.page_first,
                    page_last=body.page_last,
                )
            )
    return chunks


def _group_into_units(blocks: list[Block]) -> list[_Unit]:
    # An Item whose only block is its title ("Item 6. [Reserved]") keeps
    # that title as its body, or the Item would vanish from the index.
    sections_with_body = {block.section for block in blocks if not _repeats_a_label(block)}
    units: list[_Unit] = []
    for block in blocks:
        if block.section is None:
            continue  # "PART II" dividers: no content, nothing to cite
        if _repeats_a_label(block) and block.section in sections_with_body:
            continue
        if block.kind == BlockKind.TABLE:
            units.append(_Unit(blocks=_take_captions(units, block) + [block], is_table=True))
            continue
        previous = units[-1] if units else None
        if previous and not previous.is_table and _same_labels(previous.blocks[-1], block):
            previous.blocks.append(block)
        else:
            units.append(_Unit(blocks=[block], is_table=False))
    return units


def _take_captions(units: list[_Unit], table: Block) -> list[Block]:
    """Move the caption blocks just above a table out of the previous text unit."""
    previous = units[-1] if units else None
    if previous is None or previous.is_table:
        return []
    captions: list[Block] = []
    while previous.blocks and _same_labels(previous.blocks[-1], table) and _is_caption(previous.blocks[-1]):
        captions.insert(0, previous.blocks.pop())
    if not previous.blocks:
        units.pop()
    return captions


def _is_caption(block: Block) -> bool:
    text = block.text
    is_short = len(text.split()) <= MAX_CAPTION_WORDS
    looks_like_caption = block.kind == BlockKind.HEADING or text.endswith(":") or text.startswith("(")
    return is_short and looks_like_caption


def _repeats_a_label(block: Block) -> bool:
    # The Item title, a risk category title and a risk heading are all in the
    # chunk's prefix; repeating them in the body would only add tokens.
    return block.kind == BlockKind.HEADING and block.text in (block.section, block.subsection, block.risk_category)


def _same_labels(first: Block, second: Block) -> bool:
    return (first.section, first.risk_category, first.subsection) == (second.section, second.risk_category, second.subsection)


def _prefix(labels: Block) -> str:
    names = [labels.section, labels.risk_category, labels.subsection]
    return " > ".join(name for name in names if name)


def _text_bodies(blocks: list[Block], fits: Callable[[str], bool]) -> list[_Piece]:
    paragraph_pieces = [
        piece
        for block in blocks
        for piece in _pack(_split_to_fit(block.text, fits), " ", fits, block.page_label)
    ]
    return _pack_pieces(paragraph_pieces, "\n", fits)


def _table_bodies(caption_and_table: list[Block], fits: Callable[[str], bool]) -> list[_Piece]:
    *captions, table = caption_and_table
    caption_lines = [caption.text for caption in captions]
    page_first = caption_and_table[0].page_label
    whole_table = "\n".join(caption_lines + [table.text])
    if fits(whole_table):
        return [_Piece(whole_table, page_first, table.page_label)]
    rows = table.text.split("\n")
    header = "\n".join(caption_lines + rows[:TABLE_HEADER_ROW_COUNT])
    data_rows = rows[TABLE_HEADER_ROW_COUNT:]

    def fits_under_header(rows_text: str) -> bool:
        return fits(f"{header}\n{rows_text}")

    row_pieces = [
        piece
        for row in data_rows
        for piece in _pack(_split_to_fit(row, fits_under_header), " ", fits_under_header, table.page_label)
    ]
    return [
        _Piece(f"{header}\n{rows_piece.text}", page_first, table.page_label)
        for rows_piece in _pack_pieces(row_pieces, "\n", fits_under_header)
    ]


def _split_to_fit(text: str, fits: Callable[[str], bool]) -> list[str]:
    """Sentences, or words for a sentence that alone is too long; each fits on its own."""
    if fits(text):
        return [text]
    sentences = SENTENCE_END.split(text)
    if len(sentences) > 1:
        return [part for sentence in sentences for part in _split_to_fit(sentence, fits)]
    return text.split()


def _pack(texts: list[str], separator: str, fits: Callable[[str], bool], page_label: str | None) -> list[_Piece]:
    return _pack_pieces([_Piece(text, page_label, page_label) for text in texts], separator, fits)


def _pack_pieces(pieces: list[_Piece], separator: str, fits: Callable[[str], bool]) -> list[_Piece]:
    """Join consecutive pieces greedily while the result still fits."""
    packed: list[_Piece] = []
    for piece in pieces:
        if packed:
            joined = f"{packed[-1].text}{separator}{piece.text}"
            if fits(joined):
                packed[-1] = _Piece(joined, packed[-1].page_first, piece.page_last)
                continue
        packed.append(piece)
    return packed

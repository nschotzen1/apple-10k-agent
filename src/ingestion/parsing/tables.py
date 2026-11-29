"""Read an HTML table by column position, so each value stays under its header.

SEC tables spread one value over several cells ("$", "45,765", "%") and
give headers a colspan. Expanding colspan gives every cell a column range,
and a value belongs to the header whose range holds it. The output is a
markdown table, so a blank cell keeps its place instead of shifting the
rest of the row under the wrong header.

The header rules follow the usual SEC layout and are heuristics; the XBRL
test in tests/test_tables_xbrl.py checks them on every tagged table.
"""

import re
from dataclasses import dataclass
from enum import Enum

from bs4 import Tag

from ingestion.parsing.html_text import all_visible_text_is, clean_text, is_bold

# Pieces the filing puts in a cell of their own that belong to the value
# beside them: "$" + "45,765" -> "$45,765", "32" + "%" -> "32%".
JOINS_NEXT_PIECE = {"$", "("}
JOINS_PREVIOUS_PIECE = {"%", ")"}


# A cell that is only a number ("45,765", "10%", "(1,234)"). Years look
# the same but name a column, so they are told apart by YEAR_PATTERN.
AMOUNT_PATTERN = re.compile(r"^[$(]?[\d,.]+[%)]?$")
YEAR_PATTERN = re.compile(r"^(19|20)\d{2}$")


class HeaderSource(Enum):
    OWN = "own"
    # Taken from the table just before, e.g. p. 27's gross-margin percentages
    # under the years of the gross-margin dollars table above them.
    INHERITED = "inherited"
    NONE = "none"


@dataclass(frozen=True)
class Cell:
    # Rows count every <tr>, spacer rows included, so a rowspan can be
    # followed down to the row it ends on.
    first_row: int
    last_row: int
    first_column: int
    last_column: int
    text: str
    is_bold: bool


@dataclass(frozen=True)
class HeaderColumn:
    first_column: int
    last_column: int
    name: str


@dataclass(frozen=True)
class TableHeader:
    # Columns after expanding colspan. A header is only handed to a table
    # laid out on the same grid; otherwise its ranges would mean nothing.
    column_count: int
    # Title over the row labels ("Lease-Related Assets"), usually empty.
    label_name: str
    columns: list[HeaderColumn]


@dataclass(frozen=True)
class TableReading:
    text: str
    header: TableHeader | None
    header_source: HeaderSource


def read_table(table: Tag, previous_header: TableHeader | None) -> TableReading:
    """Read one table. previous_header is the header of the table directly
    before this one (nothing in between), or None."""
    rows = [row for row in _cell_rows(table) if row]  # empty rows are spacers
    header_rows, body_rows = _split_header_rows(rows)
    column_count = _column_count(table)
    if header_rows:
        header = _header(header_rows, column_count)
        return TableReading(_markdown(header, body_rows), header, HeaderSource.OWN)
    if previous_header is not None and previous_header.column_count == column_count:
        return TableReading(_markdown(previous_header, body_rows), previous_header, HeaderSource.INHERITED)
    return TableReading(_plain_rows(rows), header=None, header_source=HeaderSource.NONE)


def _cell_rows(table: Tag) -> list[list[Cell]]:
    rows = []
    # Column -> last row a rowspan above covers it to. Those columns are
    # taken, so this row's cells start further right (the term debt table's
    # "Maturities" spans both header rows).
    covered_until: dict[int, int] = {}
    for row_index, row in enumerate(table.find_all("tr")):
        cells = []
        column = 0
        for cell in row.find_all(["td", "th"]):
            while covered_until.get(column, -1) >= row_index:
                column += 1
            column_span, row_span = _span(cell, "colspan"), _span(cell, "rowspan")
            last_row = row_index + row_span - 1
            for covered_column in range(column, column + column_span):
                covered_until[covered_column] = last_row
            text = _cell_text(cell)
            if text:
                bold = all_visible_text_is(cell, is_bold)
                cells.append(Cell(row_index, last_row, column, column + column_span - 1, text, bold))
            column += column_span
        rows.append(cells)
    return rows


def _span(cell: Tag, attribute: str) -> int:
    span = cell.get(attribute, "1")
    return int(span) if span.isdigit() and int(span) > 0 else 1


def _column_count(table: Tag) -> int:
    return max((sum(_span(cell, "colspan") for cell in row.find_all(["td", "th"])) for row in table.find_all("tr")), default=0)


def _cell_text(cell: Tag) -> str:
    # A header cell may put each line in its own div ("Greater" / "China");
    # those lines need a space between them, which clean_text never adds.
    innermost_blocks = [block for block in cell.find_all(["div", "p"]) if not block.find(["div", "p"])]
    if not innermost_blocks:
        return clean_text(cell)
    return " ".join(text for text in (clean_text(block) for block in innermost_blocks) if text)


def _split_header_rows(rows: list[list[Cell]]) -> tuple[list[list[Cell]], list[list[Cell]]]:
    # Header rows come first. Most leave the label column (column 0) empty,
    # as in "| | 2026 | Change |"; some put a title over the labels and are
    # then told apart by being all bold, as SEC header rows are.
    header_count = 0
    while header_count < len(rows) and _is_header_row(rows[header_count]):
        header_count += 1
    return rows[:header_count], rows[header_count:]


def _is_header_row(row: list[Cell]) -> bool:
    value_cells = [cell for cell in row if cell.first_column > 0]
    # A bold row with only a label ("Gross margin percentage:") is a title
    # line inside the body, not a header: it names no column.
    if not value_cells:
        return False
    if row[0].first_column > 0:
        return True
    # A bold row with a label is a header ("Exhibit Number | Form") unless
    # it holds amounts: then it is a bold total ("Total revenue | 100").
    holds_amounts = any(AMOUNT_PATTERN.match(cell.text) and not YEAR_PATTERN.match(cell.text) for cell in value_cells)
    return all(cell.is_bold for cell in row) and not holds_amounts


def _header(header_rows: list[list[Cell]], column_count: int) -> TableHeader:
    # The lowest header row names the columns, together with any cell from
    # above that spans down into it (rowspan). A cell above that spans a
    # column adds to its name ("Years Ended" + "September 26, 2026").
    lowest_row_index = header_rows[-1][0].first_row
    all_header_cells = [cell for row in header_rows for cell in row]
    naming_cells = sorted(
        (cell for cell in all_header_cells if cell.last_row >= lowest_row_index), key=lambda cell: cell.first_column
    )
    label_name = " ".join(cell.text for cell in naming_cells if cell.first_column == 0)
    columns = []
    for cell in naming_cells:
        if cell.first_column == 0:
            continue
        names_above = [
            upper.text
            for upper in all_header_cells
            if upper.last_row < lowest_row_index and upper.first_column <= cell.first_column <= upper.last_column
        ]
        columns.append(HeaderColumn(cell.first_column, cell.last_column, " ".join(names_above + [cell.text])))
    return TableHeader(column_count, label_name, columns)


def _markdown(header: TableHeader, body_rows: list[list[Cell]]) -> str:
    lines = [
        _markdown_line([header.label_name] + [column.name for column in header.columns]),
        "|" + "---|" * (len(header.columns) + 1),
    ]
    label_end = header.columns[0].first_column
    # Body cells whose rowspan reaches later rows; each of those rows shows
    # the cell again, so its label is not lost ("Products" over A and B).
    spanning_cells: list[Cell] = []
    for own_cells in body_rows:
        row_index = own_cells[0].first_row
        carried_cells = [cell for cell in spanning_cells if cell.last_row >= row_index]
        row = sorted(carried_cells + own_cells, key=lambda cell: cell.first_column)
        spanning_cells = carried_cells + [cell for cell in own_cells if cell.last_row > cell.first_row]
        label = " ".join(cell.text for cell in row if cell.first_column < label_end)
        pieces_by_column: list[list[str]] = [[] for _ in header.columns]
        for cell in row:
            if cell.first_column >= label_end:
                pieces_by_column[_column_index(header, cell)].append(cell.text)
        lines.append(_markdown_line([label] + [_join_pieces(pieces) for pieces in pieces_by_column]))
    return "\n".join(lines)


def _column_index(header: TableHeader, cell: Cell) -> int:
    # A piece in the gap between two header ranges goes to the nearest one.
    def distance(column: HeaderColumn) -> int:
        if column.first_column <= cell.first_column <= column.last_column:
            return 0
        return min(abs(cell.first_column - column.first_column), abs(cell.first_column - column.last_column))

    return min(range(len(header.columns)), key=lambda index: distance(header.columns[index]))


def _join_pieces(pieces: list[str]) -> str:
    joined = ""
    previous = None
    for piece in pieces:
        if previous is None or previous in JOINS_NEXT_PIECE or piece in JOINS_PREVIOUS_PIECE:
            joined += piece
        else:
            joined += " " + piece
        previous = piece
    return joined


def _markdown_line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _plain_rows(rows: list[list[Cell]]) -> str:
    # Without a header there is nothing to align to; keep the cells in order.
    return "\n".join(" | ".join(cell.text for cell in row) for row in rows)

"""Check the table header rules against the filing's own XBRL labels.

Inline XBRL tags each number in the financial statements and Notes with
the period it belongs to. If tables.py put a number under the right
header, that header (or the row label, for tables whose rows are years)
names the period's year. This checks every tagged number in the filing,
not only the tables a person picked.
"""

import re
from pathlib import Path

import pytest
from bs4 import Tag

from ingestion.parsing.decoding import decode_filing
from ingestion.parsing.filing_parser import load_document, prepare_document
from ingestion.parsing.html_text import clean_text
from ingestion.parsing.tables import HeaderSource, read_table

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"
YEAR = re.compile(r"\b(19|20)\d\d\b")


@pytest.fixture(scope="module")
def filing_html() -> str:
    return decode_filing(FILING_PATH.read_bytes()).text


def context_years(filing_html: str) -> dict[str, str]:
    # Contexts live in the hidden XBRL header, which prepare_document removes.
    years = {}
    for context in load_document(filing_html).find_all("xbrli:context"):
        period_end = context.find(["xbrli:enddate", "xbrli:instant"])
        years[context["id"]] = period_end.get_text(strip=True)[:4]
    return years


def column_of(tag: Tag) -> int:
    """The first column of the cell holding the tag, counting colspan as tables.py does."""
    cell = tag.find_parent("td")
    column = 0
    for sibling in cell.find_previous_siblings("td"):
        column += int(sibling.get("colspan", "1"))
    return column


def row_label(tag: Tag, label_end: int) -> str:
    texts, column = [], 0
    for cell in tag.find_parent("tr").find_all("td"):
        if column < label_end:
            texts.append(clean_text(cell))
        column += int(cell.get("colspan", "1"))
    return " ".join(texts)


def test_every_xbrl_tagged_number_sits_under_a_header_naming_its_year(filing_html):
    """What the check cannot judge, and skips:
    - numbers inside a row label ("$0.00001 par value"): not under a header;
    - tables whose headers name no year (lease maturities by Operating /
      Finance / Total): the columns are not periods;
    - headerless tables with one value per row (debt maturities by year):
      with one column nothing can be misaligned.
    "Beginning balances" are dated to the year before the column's year,
    since they are the previous year's closing balance.
    """
    years = context_years(filing_html)
    mismatches = []
    checked_numbers = 0
    tagged_tables = [table for table in prepare_document(filing_html).find_all("table") if table.find("ix:nonfraction")]
    for table in tagged_tables:
        reading = read_table(table, previous_header=None)
        if reading.header_source == HeaderSource.NONE:
            if any(len(row.find_all("ix:nonfraction")) > 1 for row in table.find_all("tr")):
                mismatches.append(f"no header, several values per row: {clean_text(table)[:60]}")
            continue
        if not any(YEAR.search(column.name) for column in reading.header.columns):
            continue
        label_end = reading.header.columns[0].first_column
        for tag in table.find_all("ix:nonfraction"):
            column = column_of(tag)
            if column < label_end:
                continue
            checked_numbers += 1
            header_name = next(
                (c.name for c in reading.header.columns if c.first_column <= column <= c.last_column), "(between columns)"
            )
            label = row_label(tag, label_end)
            year = years[tag["contextref"]]
            accepted_years = {year, str(int(year) + 1)} if "beginning" in label.lower() else {year}
            if not any(accepted in header_name or accepted in label for accepted in accepted_years):
                mismatches.append(f"{clean_text(tag)} ({year}) under '{header_name}', row '{label}'")

    # 917 today; a big drop means tables stopped being recognised, not success.
    assert checked_numbers >= 900
    assert mismatches == []

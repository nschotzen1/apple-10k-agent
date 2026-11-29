from ingestion.parsing.filing_parser import load_document
from ingestion.parsing.tables import HeaderSource, read_table

# Shaped like the filing's MD&A tables: a spacer row, a header row whose
# cells span three columns, then rows where "$" and "%" sit in cells of
# their own. Columns 0-2 hold the row label.
OPERATING_EXPENSES = """
<table>
  <tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
  <tr><td colspan="3"></td><td colspan="3">2026</td><td colspan="3">Change</td></tr>
  <tr><td colspan="3">Research and development</td><td>$</td><td>45,765</td><td></td><td colspan="2">32</td><td>%</td></tr>
  <tr><td colspan="3">Percentage of total net sales</td><td colspan="2">10</td><td>%</td><td colspan="3"></td></tr>
</table>
"""

# The income statement: "Years Ended" spans every value column above the dates.
TWO_HEADER_ROWS = """
<table>
  <tr><td colspan="3"></td><td colspan="6">Years Ended</td></tr>
  <tr><td colspan="3"></td><td colspan="3">September 26, 2026</td><td colspan="3">September 27, 2025</td></tr>
  <tr><td colspan="3">Total net sales</td><td colspan="2">478,834</td><td></td><td colspan="2">416,161</td><td></td></tr>
</table>
"""

# Like the p. 27 gross-margin percentages: no header row of its own, the
# same nine columns as the table above it.
NO_HEADER = """
<table>
  <tr><td colspan="3">Gross margin percentage:</td><td colspan="3"></td><td colspan="3"></td></tr>
  <tr><td colspan="3">Total gross margin percentage</td><td colspan="2">48.8</td><td>%</td><td colspan="2">46.9</td><td>%</td></tr>
</table>
"""


def table_from(html: str):
    return load_document(html).find("table")


def test_values_sit_under_their_header_with_dollar_and_percent_joined():
    reading = read_table(table_from(OPERATING_EXPENSES), previous_header=None)

    assert reading.header_source == HeaderSource.OWN
    assert reading.text.split("\n") == [
        "|  | 2026 | Change |",
        "|---|---|---|",
        "| Research and development | $45,765 | 32% |",
        "| Percentage of total net sales | 10% |  |",
    ]


def test_header_rows_stack_into_one_column_name():
    reading = read_table(table_from(TWO_HEADER_ROWS), previous_header=None)

    assert reading.text.split("\n")[0] == "|  | Years Ended September 26, 2026 | Years Ended September 27, 2025 |"
    assert reading.text.split("\n")[2] == "| Total net sales | 478,834 | 416,161 |"


def test_lines_in_separate_divs_of_one_cell_keep_a_space():
    html = OPERATING_EXPENSES.replace(
        '<td colspan="3">Change</td>', '<td colspan="3"><div>Year</div><div>Change</div></td>'
    )

    reading = read_table(table_from(html), previous_header=None)

    assert reading.text.split("\n")[0] == "|  | 2026 | Year Change |"


def test_headerless_table_takes_the_header_of_the_table_before_it():
    above = read_table(table_from(TWO_HEADER_ROWS), previous_header=None)

    reading = read_table(table_from(NO_HEADER), previous_header=above.header)

    assert reading.header_source == HeaderSource.INHERITED
    assert reading.text.split("\n") == [
        "|  | Years Ended September 26, 2026 | Years Ended September 27, 2025 |",
        "|---|---|---|",
        "| Gross margin percentage: |  |  |",
        "| Total gross margin percentage | 48.8% | 46.9% |",
    ]


def test_header_of_a_table_with_a_different_column_count_is_not_taken():
    narrower = read_table(table_from("<table><tr><td></td><td>2026</td></tr><tr><td>Sales</td><td>1</td></tr></table>"), None)

    reading = read_table(table_from(NO_HEADER), previous_header=narrower.header)

    assert reading.header_source == HeaderSource.NONE


def test_table_without_any_header_keeps_its_rows_of_cells():
    reading = read_table(table_from(NO_HEADER), previous_header=None)

    assert reading.header is None
    assert reading.text == "Gross margin percentage:\nTotal gross margin percentage | 48.8 | % | 46.9 | %"


def test_header_cell_spanning_two_rows_shifts_the_cells_below_it():
    # Like the term debt table: "Maturities" spans both header rows, so the
    # second header row starts after it.
    html = """
    <table>
      <tr><td colspan="3"></td><td colspan="3" rowspan="2">Maturities</td><td colspan="3">2026</td></tr>
      <tr><td colspan="3"></td><td colspan="3">Amount</td></tr>
      <tr><td colspan="3">Notes</td><td colspan="3">2026 – 2062</td><td>$</td><td colspan="2">78,678</td></tr>
    </table>
    """

    reading = read_table(table_from(html), previous_header=None)

    assert reading.text.split("\n")[0] == "|  | Maturities | 2026 Amount |"
    assert reading.text.split("\n")[2] == "| Notes | 2026 – 2062 | $78,678 |"


def test_bold_first_row_with_a_title_over_the_labels_is_a_header():
    # Like the leases table (p. 47): the header row names the label column too.
    html = """
    <table>
      <tr><td colspan="3"><span style="font-weight:700">Lease-Related Assets</span></td>
          <td colspan="3"><span style="font-weight:700">2026</span></td></tr>
      <tr><td colspan="3">Operating leases</td><td>$</td><td colspan="2">11,636</td></tr>
    </table>
    """

    reading = read_table(table_from(html), previous_header=None)

    assert reading.header_source == HeaderSource.OWN
    assert reading.text.split("\n") == [
        "| Lease-Related Assets | 2026 |",
        "|---|---|",
        "| Operating leases | $11,636 |",
    ]


def test_bold_data_row_after_the_header_stays_in_the_body():
    # Totals are often bold; only a bold first row can be a header.
    html = """
    <table>
      <tr><td></td><td>2026</td><td>2025</td></tr>
      <tr><td><b>Total revenue</b></td><td><b>100</b></td><td><b>90</b></td></tr>
    </table>
    """

    reading = read_table(table_from(html), previous_header=None)

    assert reading.text.split("\n") == ["|  | 2026 | 2025 |", "|---|---|---|", "| Total revenue | 100 | 90 |"]


def test_body_cell_spanning_two_rows_labels_both_rows():
    html = """
    <table>
      <tr><td></td><td></td><td>2026</td><td>2025</td></tr>
      <tr><td rowspan="2">Products</td><td>A</td><td>10</td><td>9</td></tr>
      <tr><td>B</td><td>11</td><td>8</td></tr>
    </table>
    """

    reading = read_table(table_from(html), previous_header=None)

    assert reading.text.split("\n")[2:] == ["| Products A | 10 | 9 |", "| Products B | 11 | 8 |"]


def test_bold_second_header_row_naming_columns_stays_a_header():
    # Like the exhibit index: a spanning title, then a bold row of names.
    html = """
    <table>
      <tr><td></td><td colspan="2">Incorporated by Reference</td></tr>
      <tr><td><b>Exhibit Number</b></td><td><b>Form</b></td><td><b>Filing Date</b></td></tr>
      <tr><td>3.1</td><td>8-K</td><td>8/7/20</td></tr>
    </table>
    """

    reading = read_table(table_from(html), previous_header=None)

    assert reading.text.split("\n")[0] == "| Exhibit Number | Incorporated by Reference Form | Incorporated by Reference Filing Date |"

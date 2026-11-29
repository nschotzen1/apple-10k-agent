from ingestion.document_context.cross_references import CrossReference, find_cross_references

# Item number -> its subsection titles, as the filing's chunks give them.
SUBSECTIONS_BY_ITEM = {
    "1A": ["The Company’s operations and performance depend significantly on global and regional economic conditions."],
    "7": ["Gross Margin", "Provision for Income Taxes"],
    "8": ["Note 1 – Summary of Significant Accounting Policies", "Note 8 – Income Taxes"],
}


def references_in(text: str, own_item: str | None = None, own_subsection: str | None = None) -> list[CrossReference]:
    return find_cross_references(text, SUBSECTIONS_BY_ITEM, own_item, own_subsection)


def test_note_number_resolves_to_that_note_in_item_8():
    text = "(refer to Note 8, “Income Taxes” in the Notes to Consolidated Financial Statements)"

    assert references_in(text) == [CrossReference(item="8", subsection="Note 8 – Income Taxes")]


def test_part_and_item_resolve_to_the_item():
    text = "accompanying notes included in Part II, Item 8 of this Form 10-K."

    assert references_in(text) == [CrossReference(item="8", subsection=None)]


def test_heading_after_the_item_names_a_subsection_when_it_is_one():
    # "Risk Factors" is Item 1A's own name, not a subsection in it.
    text = (
        "as discussed in Part I, Item 1A of this Form 10-K under the heading “Risk Factors.” "
        "See also Part II, Item 7 under the heading “Gross Margin.”"
    )

    assert references_in(text) == [
        CrossReference(item="1A", subsection=None),
        CrossReference(item="7", subsection="Gross Margin"),
    ]


def test_item_in_last_years_report_is_not_this_filings_item():
    text = (
        "see “Management’s Discussion and Analysis” in Part II, Item 7 of the Company’s Annual Report "
        "on Form 10-K for the fiscal year ended September 27, 2025."
    )

    assert references_in(text) == []


def test_unknown_note_or_item_is_left_out():
    assert references_in("See Note 99 and Part III, Item 12 of this Form 10-K.") == []


def test_repeats_and_references_to_itself_are_left_out():
    text = "As discussed in Note 8 and again in Note 8. See also Note 1."

    assert references_in(text, own_item="8", own_subsection="Note 1 – Summary of Significant Accounting Policies") == [
        CrossReference(item="8", subsection="Note 8 – Income Taxes")
    ]


def test_mention_of_its_own_item_is_left_out():
    text = "the report, which appears in Part II, Item 8 of this Form 10-K."

    assert references_in(text, own_item="8", own_subsection="Note 1 – Summary of Significant Accounting Policies") == []


def test_note_in_last_years_report_is_not_this_filings_note():
    text = (
        "See Note 8 of the Company’s Annual Report on Form 10-K for the fiscal year ended "
        "September 27, 2025."
    )

    assert references_in(text) == []

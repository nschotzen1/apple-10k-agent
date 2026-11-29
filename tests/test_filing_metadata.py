from datetime import date
from pathlib import Path

import pytest

from ingestion.parsing.filing_metadata import FilingMetadata, read_filing_metadata

FILING_PATH = Path(__file__).parent.parent / "data" / "apple_10k_2026.htm"


def xbrl_header(**tags: str) -> bytes:
    """A minimal filing whose hidden Inline XBRL header holds the given dei: tags."""
    facts = "".join(f'<ix:nonnumeric name="dei:{name}">{value}</ix:nonnumeric>' for name, value in tags.items())
    return f'<html><body><div style="display:none"><ix:header>{facts}</ix:header></div></body></html>'.encode()


REQUIRED_TAGS = {
    "EntityRegistrantName": "Example Corp.",
    "EntityCentralIndexKey": "0000000001",
    "DocumentFiscalYearFocus": "2025",
    "DocumentType": "10-K",
    "DocumentPeriodEndDate": "June 30, 2025",
}


def test_real_filing_metadata_is_read_from_its_xbrl_header():
    metadata = read_filing_metadata(FILING_PATH.read_bytes())

    assert metadata == FilingMetadata(
        company="Apple Inc.",
        cik="0000320193",
        ticker="AAPL",
        fiscal_year=2026,
        form_type="10-K",
        period_end=date(2026, 9, 26),
        accession_number=None,
    )


def test_accession_number_is_passed_in_because_it_is_not_in_the_document():
    metadata = read_filing_metadata(FILING_PATH.read_bytes(), accession_number="0000320193-26-000026")

    assert metadata.accession_number == "0000320193-26-000026"


def test_ticker_is_optional():
    assert read_filing_metadata(xbrl_header(**REQUIRED_TAGS)).ticker is None


def test_missing_required_tag_is_named_in_the_error():
    tags = {name: value for name, value in REQUIRED_TAGS.items() if name != "EntityCentralIndexKey"}

    with pytest.raises(ValueError, match="dei:EntityCentralIndexKey"):
        read_filing_metadata(xbrl_header(**tags))


def test_period_end_with_irregular_spacing_is_read_as_a_date():
    tags = dict(REQUIRED_TAGS, DocumentPeriodEndDate="September 26 , 2026")

    assert read_filing_metadata(xbrl_header(**tags)).period_end == date(2026, 9, 26)

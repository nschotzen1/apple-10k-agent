"""Read which filing this is (company, CIK, year, form) from its Inline XBRL header.

EDGAR filings tag these facts with the SEC's "dei" (document and entity
information) names, so reading them is exact for any filer, and nobody has
to type them in. Every chunk's payload carries them, so searches can filter
to one filing and citations can name it.
"""

import re
from dataclasses import dataclass
from datetime import date, datetime

from ingestion.parsing.decoding import decode_filing
from ingestion.parsing.filing_parser import load_document

WHITESPACE_RUN = re.compile(r"\s+")
SPACE_BEFORE_COMMA = re.compile(r"\s+,")


@dataclass(frozen=True)
class FilingMetadata:
    company: str
    # The SEC's permanent id for the company, kept as text: leading zeros matter.
    cik: str
    # Optional: some filers have no traded stock. Useful for web searches.
    ticker: str | None
    fiscal_year: int
    form_type: str
    period_end: date
    # The SEC's id for this specific filing. Not inside the document, so the
    # caller passes it when known.
    accession_number: str | None


def read_filing_metadata(raw_bytes: bytes, accession_number: str | None = None) -> FilingMetadata:
    # Read from the raw document: the block parser drops this hidden header.
    document = load_document(decode_filing(raw_bytes).text)
    facts: dict[str, str] = {}
    for tag in document.find_all("ix:nonnumeric"):
        name = tag.get("name", "")
        # First occurrence wins: some names repeat (one per listed security).
        if name.startswith("dei:") and name not in facts:
            facts[name] = WHITESPACE_RUN.sub(" ", tag.get_text(" ")).strip()

    return FilingMetadata(
        company=_required(facts, "dei:EntityRegistrantName"),
        cik=_required(facts, "dei:EntityCentralIndexKey"),
        ticker=facts.get("dei:TradingSymbol"),
        fiscal_year=int(_required(facts, "dei:DocumentFiscalYearFocus")),
        form_type=_required(facts, "dei:DocumentType"),
        period_end=_parse_period_end(_required(facts, "dei:DocumentPeriodEndDate")),
        accession_number=accession_number,
    )


def _required(facts: dict[str, str], name: str) -> str:
    if name not in facts:
        raise ValueError(f"The filing's XBRL header has no {name} tag.")
    return facts[name]


def _parse_period_end(text: str) -> date:
    # Written for readers, e.g. "September 26 , 2026" (Apple's spacing).
    return datetime.strptime(SPACE_BEFORE_COMMA.sub(",", text), "%B %d, %Y").date()

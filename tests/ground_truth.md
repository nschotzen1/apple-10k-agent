# Ground truth for the required queries and the "not available" check

Read by hand from `data/apple_10k_2026.htm` (Apple FY2026 10-K, fiscal year
ended 2026-09-26, filed 2026-11-03). Page numbers are the printed footers
("Apple Inc. | 2026 Form 10-K | N"). `tests/test_queries.py` checks the
agent's answers against this list. Every value below was re-checked against
the text of its cited printed page (pp. 6-7, 27, 32).

## Query 1: top 3 risk factors and R&D as % of revenue

"Top 3" is read as the first three risk factors in filing order; the 10-K
does not rank them by severity, so the answer must state this rule.

| Fact | Value | Where |
|---|---|---|
| Risk 1 | "The Company's operations and performance depend significantly on global and regional economic conditions." | Item 1A, p. 6 |
| Risk 2 | "The Company's business can be impacted by political events, trade and other international disputes, geopolitical tensions, conflict, terrorism, natural disasters, public health issues, industrial accidents and other business interruptions." | Item 1A, p. 6 |
| Risk 3 | "Global markets for the Company's products and services are highly competitive and subject to rapid technological change, and the Company may be unable to compete effectively in these markets." | Item 1A, p. 7 |
| R&D expense FY2026 | $45,765M | Item 8 income statement, p. 32 (also MD&A p. 27) |
| Total net sales FY2026 | $478,834M | Item 8, p. 32 |
| R&D / net sales | 9.56% (calculated) | Apple's own table rounds it to "10%", MD&A p. 27 |

## Query 2: gross margin vs Microsoft, and reasons for margin pressure

| Fact | Value | Where |
|---|---|---|
| Total gross margin FY2026 | $233,602M = 48.8% (FY2025 46.9%, FY2024 46.2%) | MD&A p. 27; Item 8 p. 32 |
| Products / Services gross margin % | 39.3% / 76.2% | MD&A p. 27 |
| Why Products margin changed | Increased "primarily due to product mix and tariff refunds, partially offset by higher costs, including memory." | MD&A p. 27 |
| Why Services margin changed | Increased mainly on higher Services sales and mix, "partially offset by higher costs." | MD&A p. 27 |
| Forward-looking pressure | "gross margins will be subject to volatility and downward pressure" - refers to Part I, Item 1A | MD&A p. 27 |
| Related risk-factor text | "aggressive price competition, downward pressure on gross margins" (p. 7); new tariffs (p. 6); component supply and price increases (p. 9) | Item 1A |
| Microsoft "current" gross margin | Fetched at run time via Tavily; Microsoft's fiscal year ends June 30, so the answer must state the period and basis (annual / quarter / TTM) | web |

## Query 3 (not available): iPhone units and revenue

Asks for something the filing has (iPhone revenue) and something it does not
(units sold), to check the agent says plainly which part is missing.

- iPhone net sales FY2026: **$254,098M**, up 21% from $209,586M (MD&A,
  Products and Services Performance, p. 26; also Note 2, p. 39).
- Units sold: **not in the filing.** Apple stopped reporting unit sales at the
  start of fiscal 2019; no table or sentence in this 10-K gives a unit count.
- A web estimate (e.g. an analyst's shipment figure) is acceptable only if it
  is labelled as outside the 10-K and sourced.

## Item 1A heading structure (for the heading classifier)

33 headings between "Item 1A. Risk Factors" (p. 5) and "Item 1B." (p. 20):
5 risk categories and 28 individual risk factors. Used to measure the
heading rules. Counted from the raw HTML by full heading text;
`tests/test_heading_classifier.py` asserts the 33 and 28.

| Risk category (bold, not italic, no final ".") | Page | Risks under it |
|---|---|---|
| Macroeconomic and Industry Risks | 6 | 3 |
| Business Risks | 8 | 14 |
| Legal and Regulatory Compliance Risks | 14 | 5 |
| Financial Risks | 18 | 5 |
| General Risks | 19 | 1 |

All 28 individual risk headings are bold italic full sentences ending in
"."; the last is "The price of the Company's stock is subject to
volatility." (p. 19).

## Findings that shape the agent

1. Compute R&D % with the calculator (9.56%) and mention Apple's rounded 10%.
2. Margins rose in FY2026; the answer must say so instead of accepting the
   question's assumption of "pressure", then list the pressures Apple cites.
3. The MD&A margin sentence cross-references Item 1A, so following
   cross-references directly serves query 2.

## Parsing facts observed

- Encoding is ASCII (declared in an `<?xml ... encoding='ASCII'?>` line);
  characters like "’" are HTML entities. (An earlier browser-saved copy was
  re-encoded as Windows-1252; replaced by the EDGAR original.)
- 65 pages split by `<hr style="page-break-after:always">`: an unnumbered
  cover, an unnumbered table of contents, then printed pages 1-63. The
  footer "Apple Inc. | 2026 Form 10-K | N" sits at the bottom of each page.
- The table of contents repeats "Item 1A.", "Item 7.", etc.; the real
  Item 1A starts on p. 5, Item 7 on p. 24, Item 8 on p. 31.
- The cover page holds a hidden (`display:none`) Inline XBRL header block.
- Risk categories are bold (e.g. "Macroeconomic and Industry Risks");
  individual risk headings are bold italic; body text is regular weight.
- Tables put "$", values and "%" in separate cells; negatives use "(" ")".

# Apple 10-K Financial Research Assistant

A command-line agent that answers questions about Apple's latest annual
report (Form 10-K, fiscal 2026) with citations to section and page, and
uses web search (Tavily) for what the filing cannot say, such as a
competitor's current figures.

Design decisions and their reasons are in [DECISIONS.md](DECISIONS.md);
the facts the answers are checked against are in
[tests/ground_truth.md](tests/ground_truth.md).

## Setup

Requires Python 3.11+ and Docker.

1. Clone the repository.
2. `python3.11 -m venv .venv && source .venv/bin/activate` (any 3.11+;
   an older default `python` fails at startup on `import tomllib`)
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add `ANTHROPIC_API_KEY` and
   `TAVILY_API_KEY`.
5. Start everything: `python src/run_all.py --start-docker` (below).
   Or step by step: `docker compose up -d`, then
   `python src/ingest.py data/apple_10k_2026.htm` (once, ~25 s).

The first run downloads the embedding model (about 70 MB, needs internet
once) into fastembed's cache; after that, indexing and the tests run
without it.

The filing is already in `data/`: Apple's FY2026 10-K exactly as EDGAR
serves it, from
[Apple's filing index](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193)
(accession 0000320193-26-000026).

## Run

### Everything with one command

```
python src/run_all.py --start-docker
```

It starts Qdrant with `docker compose up -d` if it is not running
(without `--start-docker` it only tells you to), indexes the filing if the
index is empty (`--reindex` to rebuild), opens the monitoring page in your
browser, then gives you the question prompt. `exit` stops the CLI and the
monitoring page; Qdrant keeps running in Docker (`docker compose down`
stops it), so the next start reuses the index.

### Or each piece on its own

```
python src/main.py                    # ask questions; "exit" to quit (needs the index: run ingest.py first)
python src/main.py "your question"    # answer one question
python src/main.py --help             # usage (no API call)
```

Each step is printed as it happens (`[Agent] plan…`, `[Tool: Document QA - Searching Risk Factors section for "…"]`),
then the answer, its cost, and the path of the full trace in `logs/traces/`.

### The two required queries, and one the filing can't fully answer

```
python src/main.py "What are Apple's top 3 risk factors mentioned in their latest 10-K, and what percentage of total revenue did they spend on R&D?"
python src/main.py "How does Apple's gross margin compare to Microsoft's current gross margin, and what reasons does Apple cite in their 10-K for any margin pressure?"
python src/main.py "How many iPhones did Apple sell in fiscal 2026, and how much revenue did they bring in?"
```

The third checks the assignment's "information isn't available" case: the
10-K gives iPhone revenue but no unit count, and the agent should say so
rather than invent one (any web estimate labelled as outside the 10-K).

All three as tests against the ground truth (calls the paid APIs, ~$0.45):
`pytest -m live tests/test_queries.py`

Saved runs of all three, with the plan, tool calls, answer and cost, are in
[examples/](examples/). Each run's full trace is beside it
(`query_N_trace.jsonl`, copied from `logs/traces/`): every tool's input
and complete result, so each figure and URL in the answer can be traced
to what a tool returned, without running a query.

### Watching the agent (monitoring page)

```
python src/dashboard.py                      # live: questions asked in the CLI
python src/dashboard.py --traces examples    # the three saved example runs, free
```

Open http://127.0.0.1:8765 beside the CLI. It shows the models, the APIs
in use (and whether each key is set, never its value), the enabled tools,
every question with its status, cost and latency, and for the selected
question each step as it happens: the plan, each model round (tokens,
cost, time), each tool call with its input and what it returned, and the
answer. Latency is split into model, tools and other time. The page only
reads `logs/traces/` and `config.toml`, so it never calls a model.

## How it was built

1. **Expected answers first.** Before any code, the facts both queries must
   produce were read from the filing by hand into `tests/ground_truth.md`.
2. **A thin end-to-end slice next:** parse, chunk, store, tools, agent, CLI,
   just enough to answer both queries, checked against that ground truth.
   Tables, page citations, planning and cross-references came after.
3. **Test-driven throughout:** each module one behaviour at a time, the
   failing test written and run first, then the code to pass it.
4. **Reviewed, then fixed test-first:** two Codex reviews and two fresh
   Claude reviews; each finding was checked against the code before acting
   on it (DECISIONS.md lists what was fixed and what was wrong).

## Tests

`pytest` runs every test that calls no paid API (~30 s; the first run
needs the embedding model, see Setup). Tests that call Claude or Tavily
are marked `live` and only run with `pytest -m live`; keys come from
`.env`.

Lint: `ruff check src tests` (install with `pip install ruff`; settings
in `ruff.toml`).

## Architecture

```
Indexing (once):  ingest.py
  filing .htm -> parse into blocks (tables read by column position into
  markdown) -> label sections (Items) -> classify Item 1A headings
  (category or risk factor, by rules) -> label subsections -> chunk (fits the
  embedding model; tables keep captions and headers) -> resolve
  cross-references ("see Note 8") -> embed + store in Qdrant with filing
  metadata

Answering (each question):  main.py -> Agent.answer()
  question -> Claude (system prompt + tool list)
           -> tool calls -> tools run -> results back to Claude -> ... -> answer
```

- **How tools are registered:** each tool is a class in `src/tools/`
  (name, input schema, `run()`); its description for the model is in
  `prompts/tools/<name>.txt`. `src/tools/registry.py` lists every tool, and
  `config.toml` `[tools] enabled` switches them on or off.
- **How the agent picks tools:** Claude chooses, from the tool descriptions
  and the rules in `prompts/system_prompt.txt` (plan first, read financial
  statements for figures, web only for outside data, calculator for every
  calculation, cite every claim). Our own loop in `src/agent.py` runs the
  calls. At a round limit or a cost limit (checked after each model reply)
  that round's tools are the last, and one closing reply answers from what
  was gathered, marked as stopped early and saying what is missing.
- **Tools:** `search_10k`, `list_10k_subsections`, `read_10k_subsection`
  (the document QA tool, `src/tools/document_qa.py`), `tavily_search`,
  `calculator`.
- **Tables (bonus 1):** `src/ingestion/parsing/tables.py` expands `colspan` and
  `rowspan` so each value sits under its header, and writes markdown so
  blank cells keep their place. Its header rules are heuristics, so
  `tests/test_tables_xbrl.py` checks them against the filing's own XBRL
  tags: for 917 tagged numbers, the column header the number sits under
  names the year of the period XBRL gives it. It checks years only, not
  row labels or non-year columns, and skips tables whose headers name no
  year.
- **Cross-references (bonus 4):** `src/ingestion/document_context/cross_references.py`
  resolves "Note 8" or "Part I, Item 1A" to a real Item and subsection at
  indexing; passages end with "Refers to: Item 8, Note 8 – Income Taxes",
  which the agent reads when its answer depends on it.
- **Citations:** every passage a tool returns starts with its source, e.g.
  `Apple Inc. 10-K FY2026, Item 7 > Gross Margin, p. 27`. Page numbers are
  the filing's printed page footers.
- **Prompts:** `prompts/system_prompt.txt` and `prompts/tools/`. Tool
  descriptions are one file per tool rather than a single
  `tool_descriptions.txt`, so adding a tool means adding its own file, and
  a test checks every registered tool has one.
- **Settings:** `config.toml` (model, effort, cost limit, prices, tools,
  embedding model, Qdrant URL); secrets only in `.env`.
- **Monitoring:** every model and tool call is an event; the CLI prints
  them and `logs/traces/<time>_<id>.jsonl` keeps them all (tokens, cost,
  duration, inputs, full tool results, errors, Anthropic request ids).
  `src/monitoring/trace_summary.py` turns traces into totals and
  breakdowns; `src/dashboard.py` serves them with
  `src/monitoring/dashboard.html` (standard library only, bound to
  127.0.0.1).

| Folder | What it holds |
|---|---|
| `src/run_all.py` | Entry point that runs the others in order: Qdrant, index, monitoring page, CLI |
| `src/main.py`, `src/ingest.py`, `src/dashboard.py` | Entry points: the CLI, indexing, the monitoring page |
| `src/ingestion/parsing/` | HTML to blocks: text, headings, tables (as markdown), page numbers |
| `src/ingestion/document_context/` | Where each block sits and what it points to: Items, risk headings, subsections, cross-references |
| `src/ingestion/chunking/` | Blocks to chunks that fit the embedding model |
| `src/vector_db/` | Embedding model and the Qdrant store (written at indexing, searched by the tools) |
| `src/agent.py`, `src/agent_events.py`, `src/cost.py` | The tool loop, the events it reports, and what each call costs |
| `src/tools/` | The agent's tools (`document_qa.py` is the retrieval side) and their registry |
| `src/llm_clients/` | The Claude client behind the agent's model interface |
| `src/monitoring/` | Trace files, their summaries, and the monitoring page's HTML |
| `examples/` | Saved runs of the two required queries and the "not available" one, with their traces |

The paths the assignment names (`src/agent.py`, `src/tools/document_qa.py`,
`src/tools/tavily_search.py`, `src/main.py`) are kept as given. In ETL
terms, indexing is extract (`parsing/`), transform (`document_context/`,
`chunking/`) and load (`vector_db/`). Tests sit flat in `tests/`, one file
per module, named after it. There is no `src/utils/`: every helper sits
in the module that uses it, so nothing needed a shared home. The monitoring
page's HTML (`src/monitoring/dashboard.html`) is the only non-Python file
in `src/`: it is an optional extra, and the agent, tools and server are
all Python.

## Design questions

The assignment's Key Considerations for the document tool, and how this
project answers each.

| Question | What we do | Where |
|---|---|---|
| Tables vs. text | Each table is its own chunk, read by column position into a markdown table with its column headers; its caption ("(In millions)") moves in with it. A split table repeats its header row in every part | `ingestion/parsing/tables.py`, `ingestion/chunking/chunker.py` |
| Section context | Every chunk starts with its location ("Item 7 > Gross Margin, p. 27") and stores Item, subsection, risk category and pages as fields. The label is part of the embedded text, so a split part still says where it belongs | `ingestion/document_context/`, `chunker.py` |
| Chunk size and strategy | One chunk per natural unit: a risk factor, an MD&A topic, a Note. Split only above the embedding model's 512-token limit, at paragraphs, then sentences, then words. No overlap: splits fall at paragraph or sentence ends, every part starts with its section label, and `read_10k_subsection` returns all parts in order | `chunker.py` |
| Chunks that reference each other | Each chunk records its `position` in the filing and "part 2 of 3" for a split unit; `read_10k_subsection` reassembles a whole unit in order | `ingestion/chunking/filing_chunk.py`, `tools/document_qa.py` |
| Cross-references ("See Note 5", "Risk Factors") | Found by pattern at indexing and resolved to a real Item and subsection of this filing; a passage ends with "Refers to: Item 8, Note 8 – Income Taxes", which the agent reads when its answer depends on it. References to last year's report are left out | `ingestion/document_context/cross_references.py` |
| Entity relationships (revenue by region, products by segment) | Tables keep each row label with its column headers and values, so "Greater China, 2026, $X" stays together. Checked: six region, product and segment questions each retrieve the table holding that row (`tests/test_ingest.py`). Limit: no separate store of entities and their links | `tables.py` |
| Narrative ↔ table data | The MD&A paragraph and the table it explains share an Item and subsection; search usually returns the paragraph first and its table next, and reading the subsection returns both in order. The prompt takes figures from the Item 8 statements and reasons from Item 7. Limit: no link from a sentence to a specific table cell | `prompts/system_prompt.txt`, `document_qa.py` |
| Metadata for multi-hop reasoning | Company (CIK), fiscal year, form type, Item, subsection, risk category, is-table, part / parts total, position, first and last page, cross-references. The agent hops with them: search within one Item, list an Item's subsections, read one, follow "Refers to" | `filing_chunk.py`, `vector_db/qdrant_db_client.py` |

Considered and not built: labelling tables from the filing's XBRL tags
and explicit narrative-to-table links. Retrieval already finds the right
tables (above), so they would change the write-up, not the answers; see
DECISIONS.md.

## Dependencies

| Package | Why |
|---|---|
| `anthropic` | Claude, the agent's model (`claude-opus-5-5` by default) |
| `tavily-python` | Web search, as the assignment requires |
| `qdrant-client` | Vector database: filters on section and order by position, not only similarity |
| `fastembed` | Local embedding model (`BAAI/bge-small-en-v1.5`): no API cost to index |
| `beautifulsoup4`, `lxml` | Parsing the filing's HTML, including encoding detection |
| `python-dotenv` | Loads API keys from `.env` |
| `tokenizers` | Counts tokens with the embedding model's own tokenizer, so every chunk fits its 512-token limit |
| `requests` | Used by `tavily-python`; imported directly only to catch its network errors in the search tool |
| `pytest` | Tests |

## Not yet built (Phase 2)

Keyword (BM25) search beside meaning search; scoping the 10-K tools to one
filing (needed once a second filing is indexed); a citation eval (QA,
outside the agent) that matches every cited figure and URL in an answer
to the tool results in its trace, to measure how often the model drifts
from the citation rules; a second LLM provider behind `LLMClient`.

Left out on purpose: follow-up questions with conversation history. The
assignment asks for single questions ("No need to build a ... chat
application"); see DECISIONS.md.

## Known issues

- **A number in an answer may not come from a tool.** The system prompt
  requires every figure to come from the filing, the web or the calculator,
  but nothing enforces it. To check a figure, open the trace printed under
  the answer (`logs/traces/<time>_<id>.jsonl`): its `ToolCalled` lines hold
  each tool's full result. One case was checked: "R&D grew 32%" came from
  the filing's own change column (Item 7, p. 27).
- **A citation can point at the wrong passage, or an inference can read
  as fact.** Earlier runs did both: "sales grew 15%" (true, Item 7,
  pp. 25-26) cited to p. 27, where "15%" is a different figure; and "the
  gap reflects what each company sells" stated as fact. The prompt now
  sorts every statement into a cited fact, a labelled "My reading", or a
  stated gap, and the current examples follow it, but it is a rule the
  model follows, not a check (see Not yet built).
- **A calculation can skip the calculator.** An earlier query 2 run worked
  out "about three-quarters of Apple's sales are hardware" without it
  (right: 74.3%). The current examples use it for every figure, but
  nothing enforces it.

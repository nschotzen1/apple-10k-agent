# Decisions

Each line: the decision, then why.

## Where we are (2026-11-30)

- Done: both required queries and all four bonuses, tested against
  `tests/ground_truth.md` (its values re-checked against their cited
  pages); example outputs in `examples/`. Two Codex reviews; the agreed
  fixes are in (see the end of this file).
- Done: a local monitoring page (`src/dashboard.py`).
- Entries below are in the order they were made; later ones supersede
  earlier ones where they differ.

## Answer behavior (from the ground truth)

- **Answer from the evidence, not the question's assumptions.** Apple's
  margin rose in FY2026 though query 2 asks about "pressure"; the system
  prompt must make the agent say so, then list the pressures Apple cites.
- **"Top 3 risk factors": give both, clearly labelled.** First the first three
  in filing order (cited, stated as the rule, since the 10-K does not rank
  risks), then the agent's own materiality judgment, marked as judgment with
  its reasoning. Covers both readings of "top" without passing opinion off
  as the filing's. (Revised 2026-11-25; was filing order only.)
- **Compute ratios with the calculator and note the filing's own rounding**
  (R&D 9.56% vs Apple's "10%").
- **State period and basis for every external figure** (Microsoft's fiscal
  year ends June 30; annual vs quarter vs TTM).
- **Cross-reference following moves up in priority.** Query 2's MD&A margin
  sentence points to Item 1A for the reasons.

## Setup

- **Dedicated repo, clean history.** The submission is a GitHub link; the old
  sandbox's history contains unrelated take-homes.
- **Use the latest Apple 10-K (FY2026), not the FY2023 example file.** The spec
  says "latest 10-K"; the 2023 filename is only an example. Note it in the README.
- **Our own tool-calling loop, no LangChain/LlamaIndex.** Small enough to
  explain line by line; no framework behaviour to defend.
- **Aim for all four bonuses** (structured tables, page citations, planning
  step, cross-reference following). Cross-references is the largest; build last.

## Retrieval

- **Use RAG, not the whole 10-K in context.** The agent calls the LLM several
  times per question, so retrieval is roughly 10-25x cheaper; small focused
  context is more accurate; retrieved chunks are an auditable evidence trail;
  and it scales to many filings. Whole-document context stays a possible
  evaluation baseline only.
- **Design for many filings, not just Apple FY2026.** Every chunk carries
  company (CIK), accession number, fiscal year, filing date, form type and
  source URL; searches filter on them.
- **Qdrant in Docker Compose, pinned version.** Native dense + BM25 + RRF +
  metadata filters, free license, one light container. Rejected:
  Elasticsearch (native RRF is a paid tier), OpenSearch (fine, but heavier to
  run), Postgres+pgvector (its full-text ranking isn't BM25), Chroma (hybrid
  search not available locally). Second opinion from Codex agreed.
- **Hybrid search: dense vectors + BM25, fused with RRF.** Financial questions
  use exact terms ("Research and development", "Total net sales") that pure
  vector search can miss. (Superseded: not built. Search is dense-only, and
  the agent reaches the income statement by searching within Item 8 or
  reading it by title;
  BM25 is under "Not yet built" in the README.)
- **Local embeddings via `fastembed`.** No extra API key for reviewers;
  deterministic; same library produces the BM25 sparse vectors for Qdrant.
- **Chunk by document structure, not by page.** Section (Item) -> subsection
  (e.g. one risk factor) -> paragraphs; each table is one whole chunk rendered
  as markdown with its headers. Page is a label: this filing has a
  "Form 10-K | N" footer on all 63 pages, so page citations are real. Filings
  without footers fall back to section-only citations.
- **To verify when building:** the Qdrant version needed for BM25, and
  whether `QdrantClient(":memory:")` supports the hybrid query (would let
  tests run without Docker).

## Build order

- **Step 0: write the ground truth before code.** Expected facts for both
  required queries (values, headings, pages) read from the filing by hand;
  every later step is checked against it.
- **Phase 1: thin end-to-end slice first.** Parser -> chunker -> Qdrant
  (dense only) -> document_qa, tavily, calculator -> one Anthropic adapter,
  one model -> agent loop -> minimal CLI -> run both queries vs ground truth.
  Proves the required answers before investing in infrastructure.
- **Phase 2: improve, each change justified by an observed failure.** Hybrid
  BM25, table extraction, planner + two model roles, OpenAI adapter + cost,
  cross-references, README + example outputs, then the clarity loop. Nothing
  from the decisions above is dropped; only reordered. (Codex review, agreed.)
- **Test behaviors, not one file per module.**
- **Known parsing risks to test:** encodings vary (this filing is ASCII with
  HTML entities; others may be UTF-8 or Windows-1252); the
  table of contents repeats "Item 1A" etc.; blocks at page breaks need the
  right page; SEC tables split "$" and values into separate cells and use
  parentheses for negatives.

## Structure and tooling

- **Keep every file name the assignment specifies** (`src/agent.py`,
  `src/tools/document_qa.py`, `prompts/system_prompt.txt`, ...). Reviewers
  will compare against it; extra files are one concept each.
- **A calculator tool.** LLMs slip on arithmetic; the trace then shows the
  inputs and result of "R&D / revenue", which is auditable.
- **Indexing is a separate command (`src/ingest.py`).** It is slow and runs
  once per filing; chatting is fast and frequent. `main.py` says "run ingest
  first" if the index is empty.
- **Two kinds of tests.** Offline unit tests per module (real filing, fake
  LLM) run every step; `tests/test_queries.py` hits real APIs and is skipped
  without keys.
- **Filing saved as `data/apple_10k_2026.htm`.** It is HTML; matches the
  spec's naming style.
- **The filing is EDGAR's original bytes, not a browser save.** Taken from
  the complete submission file (`0000320193-26-000026.txt`), because both a
  browser save (adds extension markup, re-encodes) and the served `.htm`
  (SEC's CDN injects a bot-check script) alter it. Verified byte-identical
  to the served copy minus that script.
- **File tree (agreed 2026-11-25):** `src/ingestion/` = `filing_block.py`
  (parser output types), `decoding.py`, `pages.py`, `sections.py`,
  `filing_parser.py`, `heading_classifier.py`, `chunker.py`, `filing_metadata.py`;
  `src/vector_db/` = `embeddings.py`, `vector_store.py`, `qdrant_db_client.py`;
  `src/llm_clients/` = `llm_client.py` (chat interface), `anthropic_client.py`,
  `jev_client.py`; plus the spec's `main.py`, `agent.py`, `tools/`,
  `prompts/`, and `ingest.py`, `config.py`. One concept per file.
- **`src/llm_clients/` holds every external model client, usable anywhere**
  (was `src/llm/`). Jev classifies rather than chats, so it does not
  implement the chat `LLMClient` interface; it just lives beside it.
- **Settings in `config.toml` (repo root), loaded by `src/config.py` into
  one read-only settings object.** Tunable choices are edited in one
  readable file, not code; Python 3.11's `tomllib` needs no dependency.
  Secrets stay in `.env`. Facts about the HTML format (footer length, bold
  weight) stay as code constants: they describe documents, nobody tunes
  them. Settings are added as each feature needs them, not up front.
- **Jev is switchable: `use_jev` in `config.toml`.** If on but no key is
  set, rules decide alone and a warning is logged; no crash.
- **Jev override threshold 0.7, provisional.** Measured: 33/33 correct in
  3 runs, correct answers never below 0.74; rules and Jev agreed on all 33,
  so the threshold is untested on real disagreements.
- **Tavily key: free tier, no pay-as-you-go.** User is creating it.
- **Strict TDD.** One behaviour at a time: failing test, then code. Tests use
  the real filing plus tiny hand-written HTML snippets for edge cases.

## Extensibility

- **Parser outputs blocks, nothing more.** `ParsedFiling` = ordered blocks
  (heading / paragraph / table) labelled with section, subsection, page and
  style. Chunking, embedding and storage are separate steps, so a future PDF
  parser only has to produce the same `ParsedFiling`.
- **`VectorStore` interface in front of Qdrant** (`add`, `search`). The rest
  of the code never imports Qdrant; tests use an in-memory store; swapping
  databases is one new class. Same idea as `LLMClient`.
- **Core API is `Agent.answer(question) -> Answer`** (text, citations, tool
  calls, usage), with tool activity reported through a callback. The CLI is
  a thin wrapper; a web API/UI later is another wrapper. No API layer now:
  the spec asks for CLI only.
- **Inline XBRL noted, not used yet.** The filing tags financial facts
  (e.g. `us-gaap:ResearchAndDevelopmentExpense`); a Phase 2 option for exact
  figures instead of table parsing.

## Parsing

- **Encoding detected, not assumed: BeautifulSoup's `UnicodeDammit`.** It
  checks BOM, then the declared charset, then statistical detection; already
  installed with bs4. The detected encoding is recorded in `ParsedFiling`.
- **Undecodable bytes: warn and record, don't fail.** Bad bytes become "�",
  a warning is logged and `has_undecodable_characters` is set; a few garbled
  characters still leave a 10-K usable.
- **A declared charset beats UnicodeDammit's windows-1252 fallback.** With
  one invalid byte, UnicodeDammit drops the declared UTF-8 and silently
  garbles every non-ASCII character; we decode with the declared charset
  and replace only the bad bytes. A byte-order mark still wins.
- **Page boundary = any element styled `page-break-before/after: always`,**
  not the `<hr>` tag: the CSS is what makes it a break, and other filers put
  it on `<div>`/`<p>`. One function, easy to change. Known limit: only
  `<body>`'s direct children are checked (true for Apple; 0 nested breaks).
- **Page label = last short line before the break, ending in a label** (a
  bare "63" or "... | 63"). Stored as text, not int, so "F-1" or "ii" can be
  added later without changing types. Only numeric labels are built now
  (YAGNI); other filers' formats not checked yet, by choice.
- **Pages: printed footer number, else none.** Footer numbers are validated
  (1..N, no gaps/duplicates; warn, don't crash). With no footers, page is
  `None` and citations use the section only (the spec allows that). Counting
  CSS page breaks ("approx. page N") is a Phase 2 extension point; it will
  add a `page_source` field so citations never overclaim. Not added yet:
  with only "footer" or "none", `label is None` already says it.

## LLM

- **Two model roles: a cheap `PLANNER_MODEL` and a strong `AGENT_MODEL`.**
  Planning needs no retrieved text, so a cheap model does it well (and it is
  the "planning step" bonus); tool use and the cited answer depend on
  retrieval quality, which is what's graded, so they get the strong model.
- **Both roles default to the same model, each overridable per run by flag.**
  Works with one key; the cost/quality trade is a config change, not code.
- **Anthropic and OpenAI adapters behind one small `LLMClient` interface.**
  The user has both keys; the agent loop stays provider-neutral.
- **Print token usage and estimated cost per role after each answer.**
  Makes the cost side of the two-model split visible.
- **Jev (TypeSafe) validates heading classification at ingestion** (decided
  2026-11-25; replaces "Jev deferred"). Italic alone is too flaky to decide
  "risk category vs individual risk", which query 1 depends on. Rules
  propose (italic, and full sentence ending in "." vs short title), Jev's
  Choice question checks every heading in one call; disagreements are
  logged, Jev wins only above a confidence threshold. The threshold is
  measured on the 33 known Item 1A headings (5 categories, 28 risks), not
  guessed: Jev publishes no accuracy figures. Model pinned to `jev-1.14.0`
  (`jev-latest` moves). Results are stored at ingestion so chat answers
  never vary with Jev. `TYPESAFE_API_KEY` is optional: without it the rules
  decide alone and say so, so reviewers need no third key. Cost: about
  $0.042 per million input tokens (official docs), output free.
- **Heading rules tie-break: the sentence rule wins.** If "italic" and
  "full sentence ending in '.'" disagree and there is no Jev answer, the
  sentence rule decides (it reflects what a risk heading is; italic is one
  filer's habit), with a warning. If the rules disagree and Jev answered,
  Jev decides at any confidence: the threshold protects a confident rule
  answer, and there is none. Live check: rules and Jev agree on all 33
  Item 1A headings, 3 runs out of 3, no warnings.
- **Ingestion steps run in a fixed order in `ingest.py`:** parse -> sections
  -> classify headings -> subsections -> chunk -> embed -> store. Each step
  is blocks in, blocks out, and tested on its own. `parse_filing` stays a
  pure HTML -> blocks step (heading classification needs Jev and settings).
- **Subsections, per Item:** Item 1A = one per risk factor (category titles
  end a risk, start nothing); Item 7 = one per MD&A heading; Item 8 = one
  per financial statement, Note, or auditor's report (inner Note headings
  don't split it; the auditor's reports would otherwise fall under Note
  14). Other Items: none yet. A citation can then name the exact unit.
- **Pipeline configuration: fixed step order in code, optional behaviour in
  `config.toml`** (like `use_jev`). Steps depend on each other (classify
  needs sections, subsections need roles), so a configurable order could be
  invalid and would need a step registry nobody needs yet.
- **Embedding model: `BAAI/bge-small-en-v1.5` via fastembed.** 384-number
  vectors, ~70 MB, fast on CPU, widely used for retrieval. It reads at most
  512 tokens and silently cuts off the rest, so chunk size follows it.
  Rejected: nomic-embed-text-v1.5 (8,192 tokens, fewer splits, but ~500 MB,
  slower, needs query/document prefixes, and long chunks match less sharply).
- **Chunk limit is in tokens, measured with the model's own tokenizer,** not
  words: numbers and tables tokenize unevenly. Over-limit text is split at
  paragraph, then sentence boundaries; big tables by rows with the header
  repeated. A test checks every real chunk fits.
- **Every chunk starts with a label prefix** ("Item 1A. Risk Factors > risk
  heading (part 2 of 3)"), embedded with the text, so a split part still
  says what it belongs to.
- **Chunk text and labels live in the Qdrant payload** (no separate text
  store): `text`, `section`, `subsection`, `risk_category`, `part`,
  `parts_total`, `position`, pages, and filing fields. Stable ids (accession
  number + position) so re-ingesting overwrites. Payload indexes allow
  filter-only queries (scroll), e.g. listing the risk factors in filing
  order without any vector search.
- **Table captions move into the table's chunk.** A heading, a line ending
  in ":" or a short "(In millions)" line directly above a table joins the
  table chunk (and repeats in each part of a split table), so a number
  never loses its units. Found by inspecting real chunks: the income
  statement had lost "(In millions)".
- **Item-title-only Items keep a chunk** ("Item 6. [Reserved]"), and
  "PART I-IV" dividers get none. Both found by the "no text lost" test.
- **Phase 2 table work, noted:** adjacent tables can share one year header
  (MD&A gross margin % table has no year row of its own); carry headers
  across, and merge "$"/"%" cells into their values.
- **Folder `src/vector_db/` (was `retrieval/`):** the embedding model,
  the store interface and the Qdrant client. Ingestion writes to it and the
  document_qa tool reads from it, with the same model on both sides;
  "retrieval" named only the reading side. Chosen by the user.
- **Naming: `<technology>_client.py` is the implementation for one external
  technology** (`anthropic_client.py`, `jev_client.py`,
  `qdrant_db_client.py`), behind an interface named for the concept
  (`llm_client.py`, `vector_store.py`). `qdrant_db_client`, not
  `qdrant_client`, to avoid sharing a name with the Qdrant library.
- **`filing_metadata.py` reads which filing a chunk came from** (company,
  CIK, fiscal year, form type, period end) from the filing's own Inline
  XBRL `dei:` tags: exact, works for any filer, nothing typed by hand.
  Accession number optional (not inside the document). Every chunk's
  payload carries these fields; chunk id = CIK + year + form + position.
- **Qdrant runs from `docker-compose.yml`, pinned version, with a data
  volume.** Tests use Qdrant's in-memory mode where it supports what we
  need; otherwise they need the Docker instance and are skipped without it.
- **The store owns the embedding model**: it embeds chunks on `add` and
  the question on `search`, so both sides always use the same model.
- **Collection named after the embedding model** (`filings__bge-small-en-v1.5`):
  vectors from different models can't be compared, so changing the model
  starts a new collection. Tests use the prefix `test_filings`, because
  sample chunks share ids with Apple's real ones and would overwrite them.
- **Chunks carry `item` ("1A", "7") for filtering**, so callers and
  cross-references need not know exact Item titles. `subsections_only`
  leaves out an Item's introduction, so Item 1A + first parts lists exactly
  the 28 risk factors.
- **Qdrant server v1.20.0 + qdrant-client 1.20.0**, matching minor versions,
  both over two weeks old (v1.20.2 was 9 days old). In-memory mode supports
  filters, ordering, counts and hybrid RRF, so tests need no Docker; one
  test also runs against the server when it is up.
- **Evidence for Phase 2 BM25 (observed, dense-only search):** "research and
  development expense" and "total net sales" do not return the income
  statement (p. 32) in the top 5; MD&A p. 27 (which also has R&D $45,765
  and "10%") comes first. Query 2's margin searches are already good.
- **Adding a filing deletes its old chunks first** (matched by CIK + year +
  form). Stable ids alone overwrite only matching positions; a re-chunk
  with fewer chunks would have left stale ones behind.
- **`ingest.py`: `ingest_filing()` does the work, `main()` only wires it**
  (settings, `.env`, Qdrant URL from `config.toml`). Tests call
  `ingest_filing()` with in-memory Qdrant; `main()` is run by hand.
  `use_jev = true` with no TYPESAFE_API_KEY warns and continues on rules.
- **`.env` loaded with python-dotenv 1.2.4**: the standard small library
  for it; only `main()` entry points load it, so tests never read real keys.
- **Agent model: `claude-opus-5-5` at effort `high`, both in `config.toml`.**
  Opus 5.5 is Anthropic's current default model; its own effort default is
  `medium`, raised because answer quality is what's graded. Switching
  model or effort is a config edit, not code. (User, 2026-11-26.)
- **Follow-up questions (conversation memory): wanted, not in Phase 1.**
  Where history is stored (which DB) and its schema get their own
  discussion first. Phase 1 `Agent.answer(question)` stays stateless.
- **`LLMClient` interface now (option A).** Neutral fields (text, tool
  calls, usage) plus the provider's own reply as an opaque item the agent
  sends back unchanged, because Claude requires its earlier reply, thinking
  blocks included, to come back exactly as it was.
- **A tool = schema in code + description in `prompts/tools/<name>.txt`.**
  The schema must match what `run()` accepts, so it is code; the
  description is a prompt, and the spec wants prompts in files. Paired by
  name; a test checks every tool has exactly one description file. One file
  per tool instead of the spec's single `tool_descriptions.txt`: no
  home-made section parser (README says why).
- **Explicit tool registry, on/off per tool in `config.toml`.** Adding a
  tool = code file + description file + one registry line. No
  auto-discovery (magic). Admins may later change config/descriptions, never
  upload code; runtime-added tools would come through MCP.
- **Three 10-K tools:** `search_10k`, `list_10k_subsections`,
  `read_10k_subsection`: each easy for the model to pick, each one store
  call. Not one tool with an `action` field.
- **Monitoring: the agent emits events; the CLI prints them and a JSON-lines
  trace per question goes to `logs/traces/`.** Events: question, LLM call
  (model, tokens, cost, time, stop reason, request id), tool call (input,
  duration, result size or error), answer. OpenTelemetry later, if wanted.
- **Cost and effort control in `config.toml` `[agent]`:** model, effort,
  `max_cost_per_question_usd` (checked after each model reply, so one
  reply can go past it; the loop then stops and says so). Prices copied
  from Anthropic's pricing page with the date (no API returns prices). At
  startup the Models API checks the model supports the chosen effort.
- **Tavily via the official `tavily-python` package,** basic depth (1
  credit per search), at most 5 results.
- **Calculator parses arithmetic itself (Python `ast`), never `eval`:** the
  model writes the expression, so it must not be able to run code.
- **anthropic SDK 2.8.0** (newest release over two weeks old; 2.9-2.14
  are 2-10 days old). Messages API through `client.beta.messages` only
  because the refusal fallback is a beta parameter.
- **Prompt caching on (`cache_control` ephemeral, one parameter).** Each
  loop round re-sends system prompt, tools and history; cached input costs
  5% of the normal price.
- **Refusal fallback is a config switch,** since not every model offers it
  (Claude Haiku 5.5 does not).
- **Planning step in Phase 1 = the system prompt asks for a visible plan
  before the first tool call;** the CLI prints it. The separate cheap
  planner model stays a Phase 2 option.
- **Live query tests are opt-in (`pytest -m live`).** They cost ~$0.35 and
  need Qdrant; a plain `pytest` must stay free and offline.
- **Phase 1 end-to-end result (2026-11-26):** both required queries match
  the ground truth. Q1: 9.56% (45,765 / 478,834), first three risks, p. 32,
  $0.07, 24 s. Q2: Apple 48.8% (p. 27), says the margin rose, follows MD&A
  to Item 1A, Microsoft FY2026 67.9% from its earnings release, $0.15, 36 s.
- **Codex works on its own branch in a separate git worktree** for
  well-specified tasks, commits there; Claude reviews the diff and the user
  approves the merge. Keeps design decisions with the user and avoids two
  agents writing to one branch. Codex's sandbox cannot write git's lock
  file even with extra writable roots, so Codex edits and tests, and
  Claude commits (with Codex credited) after review. Launch with stdin
  closed (`< /dev/null`), or `codex exec` waits for input forever.
- **HTML parser (lxml), with `XMLParsedAsHTMLWarning` silenced.** EDGAR
  files start with an `<?xml?>` line, which triggers the warning, but the
  HTML parser reads them correctly and tolerates the malformed markup some
  filers produce; the XML parser would fail on any filing that isn't
  well-formed.

## Codex review of Phase 1 (2026-11-26)

- **Fixed:** subsection listings named a heading once per table under it
  (Item 8: 73 instead of 20); tools asked for in the last allowed reply
  ran for nothing; tests calling paid APIs ran under a plain `pytest`
  when keys were exported (now all marked `live`); re-ingest deleted the
  old chunks before embedding the new ones; a failing trace listener
  stopped the answer; traces kept only 300 characters of each result; a
  half-known page range printed "None"; startup errors blamed Qdrant for
  embedding-model failures.
- **Live query tests check meaning, not exact wording** (e.g. "rank", not
  "order"), since the model phrases the same correct answer differently
  each run.
- **Deferred: scoping document tools to one filing.** Only one filing is
  indexed; which filing a question means is a design question for when a
  second one is added.
- **Deferred: paging Qdrant listings.** The filing is 214 chunks against a
  1,000 limit; a listing that reaches it logs a "truncated" warning.
- **Kept: the registry's fixed factory signature.** With five tools it is
  the clearer form; revisit when a tool needs a new dependency.
- **Deferred to Phase 2: table headers shared across adjacent tables**
  (the p. 27 percentage table loses its year row), with table extraction.
  (Superseded: built with bonus 1, see Tables below.)
- **Unsourced numbers in answers: a known issue, checked by hand from the
  traces; no checker built.** Every number the agent states should come
  from a tool result or the calculator; the prompt says so but nothing
  enforces it. Each trace in `logs/traces/` holds the answer and the full
  tool results, which is enough to check a figure. A checker isn't worth
  building for this exercise. (Prompted by "R&D grew 32%", which the trace
  showed was copied from the filing's change column, not made up.)
- **No conversation history.** The assignment asks for a CLI where users
  "type queries and get responses" and says "No need to build a web UI or
  chat application"; the required queries and bonuses are all
  single-question. Each question is answered on its own. If wanted later:
  SQLite (`conversations`, `turns` with question, answer, trace path, cost).

## Tables (bonus 1, 2026-11-26)

- **Tables are read by column position** (`src/ingestion/tables.py`):
  `colspan` and `rowspan` are expanded so every cell has a column range;
  leading rows with no text in the label column, or entirely bold, are
  headers (a column's name joins all header cells above it, e.g. "Years
  Ended September 26, 2026"); values go
  under the header whose range holds them, with `$` and `%` joined to them;
  output is a markdown table so blank cells keep their place. Before, empty
  cells were dropped, which put the 2025 "Percentage of total net sales"
  under "Change" (p. 27).
- **A headerless table takes the header of the table just before it** only
  if nothing came between them and both have the same column count (the
  p. 27 gross-margin percentages, which lost their years).
- **These rules are heuristics, so they are checked, not trusted:** XBRL
  tags give each number in 37 of 68 tables (statements, Notes) its exact
  period, and an offline test asserts every tagged number's column header
  holds its period's year. MD&A tables are not tagged.
- **No Jev check on tables (tried, measured, dropped).** Asked whether each
  untagged table was read right, Jev raised no false alarms on 15 correct
  tables but caught only 10 of 15 with a row shifted one column, and
  flagged none of the 20 real untagged tables. It added nothing the XBRL
  test and the p. 27 tests do not already give, so it is not worth the
  extra code and API dependency at ingest. Tables are read by the
  heuristics alone, checked by those tests.
- **Rejected: Claude converting each table at ingest.** Layout-independent,
  but varies between runs, costs per filing and needs its own validation;
  the next step if another filer's tables fail the XBRL test.

## Cross-references (bonus 4, 2026-11-26)

- **References are found by pattern and resolved at indexing**
  (`src/ingestion/cross_references.py`). The filing has no links in its
  body text (its 102 internal links are table-of-contents page numbers),
  so "Note 8", "Part II, Item 7" and "Item 1A of this Form 10-K" (plus
  "under the heading “X”" when X is a subsection) are matched in the text
  and kept only if they name an Item or subsection that exists here.
- **Left out on purpose:** a bare "Item 8" (could be part of a title),
  references to last year's report ("... of the Company's Annual Report
  on Form 10-K for the fiscal year ended ..."), and a chunk pointing at
  its own Item or subsection.
- **Following stays the agent's choice:** each passage ends with
  "Refers to: Item 8, Note 8 – Income Taxes", the exact arguments for
  read_10k_subsection, and the system prompt says to read the target when
  the answer depends on it. Appending every target's text automatically
  would bloat each tool result with Notes the question may not need.

- **Jev removed entirely (2026-11-26).** The heading check agreed with the
  rules on all 33 Item 1A headings in every run and never changed a
  result; like the table check, it added nothing on this filing while
  costing a third API key, a dependency and code. Headings are classified
  by the two rules; when they disagree the sentence rule decides and the
  heading is logged, which is the signal to revisit on another filer.
  Earlier entries about Jev describe what was tried.

## Codex final review (2026-11-26)

- **Fixed, each with a test:** a bold total row was read as a header
  (now: a bold labelled row is a header only if it holds no amounts;
  years count as names, since the exhibit index has a bold header of
  names under a spanning title); a body cell spanning rows now labels
  every row it covers; a Note in last year's report no longer resolves to
  this filing; a trace that cannot be written no longer crashes the CLI.
- **Prompt rules added:** risks named in the agent's own judgment must be
  read and cited (the query 1 example named two without a citation); a
  competitor's "current" figure is its latest self-reported period, with
  the latest fiscal year beside it when periods differ (the query 2
  example used an undated data-site figure). Examples re-run after.
- **README states what the XBRL test proves:** years under headers only.
- **Example traces committed to `examples/`** so a reviewer (and the
  monitoring page) can see every tool result without paying for a query.
- **Not done: claim-by-claim citation checking in the live tests.** That
  is an evaluation system, too large for this exercise.
- **Monitoring page: standard library, no new dependency** (over
  Streamlit): every dependency kept is one the agent uses. It reads the
  existing traces and `config.toml`, so the agent does not change. It
  shows whether each API key is set, never its value.

## Presentation round (2026-11-29)

- **CLI tool lines worded like the assignment's example**
  (`[Tool: Document QA - Searching Risk Factors section for "..."]`): the
  example is written for a person; exact arguments stay in the trace and
  on the monitoring page.
- **Folders by stage, revised after Codex's review:** `ingestion/` is
  split into `parsing/`, `document_context/` (where text sits in the
  filing and what it points to) and `chunking/`; trace and dashboard code
  moves to `monitoring/`. The paths the assignment names (`src/agent.py`,
  `src/tools/`, `src/main.py`) stay, as decided earlier, so `qa_agent/`
  was dropped; `vector_db/` stays because indexing writes it and the tools
  read it. Tests stay flat, one file per module. ETL is a README mapping.
- **No XBRL table labels or narrative-table links.** Measured first, at no
  cost: six region, product and segment questions all retrieve the right
  table in the top six, usually second after the MD&A text explaining it,
  because tables keep row labels and column headers together. The links
  would change the write-up, not the answers. The measurement becomes a
  test, and the README answers those two questions with it.
- **Codex was wrong on one point:** it said the query 1 example cites risk
  #21 without reading it; the trace shows the read (9th tool call) and its
  text supports every claim.

- **One launcher, `src/run_all.py`:** Qdrant up -> index if empty -> monitoring
  page -> question prompt, in one process. Starting Docker needs
  `--start-docker`: starting containers on someone's machine should be
  asked for; without it the script says the command to run. Indexing is
  skipped when the index has chunks (`--reindex` forces it) to save 25 s
  per start. It calls `ingest_filing` directly, not `ingest.main`, whose
  INFO logging would flood the question prompt.

## Pre-submission review (2026-11-30)

- **Reviewed against the assignment PDF before handing in.** Every
  requirement and all four bonuses are covered; the 310 offline tests
  pass; the figures in the example answers match the filing.
- **Ground truth re-checked against its cited pages** (risk titles
  pp. 6-7, MD&A p. 27, income statement p. 32); its "awaiting
  spot-check" notes are closed.
- **`requests` and `tokenizers` pinned in `requirements.txt`.** The code
  imports both directly; before, they arrived only as other packages'
  dependencies, so an upstream change could have broken a fresh install.
- **Live re-run after the cleanup:** both required queries pass
  (`pytest -m live`). Query 1: $0.12, 10-K tools and calculator, no web
  search. Query 2: $0.21, 10-K tools, Tavily and calculator. The README's
  cost estimate is raised from ~$0.25 to ~$0.35 to match.
- **Submitted as a private GitHub repo, shared with the reviewers as
  invited collaborators.** They get full read access; the work stays out
  of public view.
- **AI-assisted development stays visible.** `CLAUDE.md` (the working
  agreement), the clarity-review skill, the Codex reviews recorded here
  and the Co-Authored-By lines are kept: how the work was directed and
  checked is part of what the submission shows.
- **A stray untracked prompt file (`tavily_prompt.txt`) was deleted, not
  committed.** It held only an instruction for an agent to fetch and run
  an outside setup file; it was not acted on.

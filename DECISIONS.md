# Decisions

Each line: the decision, then why. This is the current design; ideas that
were tried and dropped are under [How it evolved](#how-it-evolved) at the end.

## Status (2026-11-30)

- Both required queries and all four bonuses work, checked against
  `tests/ground_truth.md`. A third saved query shows what the agent does
  when the filing lacks the answer. Saved runs and full traces are in
  `examples/`.
- 322 offline tests pass (`pytest`, ~35 s, free); 5 live tests call the
  paid APIs (`pytest -m live`, ~$0.45).
- Reviewed before submission by three Codex reviews and two fresh Claude
  reviews; the agreed fixes are in.

## How the agent should answer

- **Answer from the evidence, not the question's assumptions.** Apple's
  margin rose in FY2026 although query 2 asks about "pressure"; the agent
  says so, then lists the pressures Apple cites.
- **"Top 3 risk factors": give both readings, labelled.** First the first
  three in filing order (the 10-K does not rank risks, and the answer says
  so), then the agent's own judgment of the most material, marked as
  judgment and read and cited like the rest.
- **Every statement is a cited fact, a labelled reading, or a stated
  gap.** The prompt's answer rules open with this. A cause or superlative
  no source states ("the gap reflects what each company sells") is the
  model's reading and says so ("My reading: ..."); a figure is cited to the
  passage that states it, not one that merely contains the same number.
  Reason: the third review found such sentences in live answers, and a
  citation proves a fact, not an inference. Checking how often the model
  drifts from this is QA, not part of the agent: an eval that matches each
  cited figure to the trace is the next step, not built.
- **Every calculation goes through the calculator tool,** and the filing's
  own rounding is noted (R&D 9.56% vs Apple's "10%"). LLMs slip on
  arithmetic; the trace then shows each calculation's inputs and result.
- **External figures state their period and basis.** A competitor's
  "current" figure is its latest self-reported period, with its latest
  fiscal year beside it when they differ (Microsoft's year ends June 30).
- **Say what the filing does not contain.** Asked for iPhone units, the
  agent gives the revenue the 10-K has, says it reports no unit count, and
  labels any web estimate as outside the 10-K (`examples/query_3_*`).
- **Planning step = a visible plan before the first tool call,** asked for
  in the system prompt and printed by the CLI. One prompt rule; a separate
  planner model would add a second call for no measured gain.

## Scope

- **Our own tool-calling loop, no LangChain or LlamaIndex.** Small enough
  to explain line by line; no framework behaviour to defend. The
  Anthropic SDK's beta tool runner is not used for the same reason.
- **RAG, not the whole 10-K in context.** Each question makes several model
  calls; small retrieved context is far cheaper, sharper, and leaves an
  auditable trail of what the agent read.
- **One question, one answer: no conversation history.** The assignment
  asks for a CLI that answers queries and says no chat application is
  needed. If wanted later: SQLite with `conversations` and `turns`.
- **Single filing.** Every chunk carries company, fiscal year and form, so
  more filings fit the store, but the tools do not yet filter by filing;
  which filing a question means is a design question for when a second one
  is added.
- **Not built, listed in the README's next steps:** BM25 hybrid search,
  an automatic check that every number in an answer came from a tool,
  claim-by-claim citation checks in the live tests, a second LLM provider.

## Data and setup

- **The latest Apple 10-K (FY2026), not the FY2023 example file.** The
  assignment says "latest 10-K".
- **The filing is EDGAR's original bytes** (`data/apple_10k_2026.htm`),
  taken from the submission file. A browser save re-encodes it, and the
  served `.htm` carries an injected bot-check script.
- **Settings in `config.toml`, secrets in `.env`.** Everything tunable
  (model, effort, limits, prices, enabled tools) is one readable file;
  Python's `tomllib` needs no dependency. A missing or mistyped setting
  (e.g. `max_tool_rounds = "10"`) ends the program at startup with a
  one-line message naming it.
- **Pinned versions:** Qdrant server and client 1.20.0 (matching minor
  versions), anthropic SDK 2.8.0, python-dotenv 1.2.4; each the newest
  release over two weeks old. `requests` and `tokenizers` are pinned
  because the code imports them directly.
- **Tavily on the free tier,** basic depth (1 credit per search), 5 results.

## Parsing (`src/ingestion/parsing/`)

- **Encoding detected, not assumed** (BeautifulSoup's `UnicodeDammit`); a
  declared charset beats its Windows-1252 fallback, and undecodable bytes
  are replaced and logged rather than failing the whole filing.
- **lxml's HTML parser,** with the `<?xml?>` warning silenced: it reads
  EDGAR files correctly and tolerates malformed markup that an XML parser
  would reject.
- **Pages split at any element styled `page-break-before/after: always`;**
  the page label is the printed footer number ("... | 27"). Labels are
  text, so "F-1" could be added later. A filing without footers gets
  section-only citations, never a guessed page.
- **A block whose text is entirely bold is a heading.** The filing has no
  heading tags; bold (font weight ≥ 600) is how it marks them.
- **Tables are read by column position** (`tables.py`): `colspan` and
  `rowspan` are expanded, header rows are joined into column names, `$`
  and `%` are joined to their numbers, and the output is a markdown table
  so blank cells keep their place (bonus 1).
- **A bold labelled row is a header only if it holds no amounts;** a bold
  total stays in the body.
- **A headerless table borrows the header of the table directly above**
  when nothing comes between them and the column counts match (the p. 27
  gross-margin percentages have no year row of their own).
- **These table rules are checked, not trusted:** an offline test asserts
  that every XBRL-tagged number in the statements and Notes sits under a
  column header holding its period's year. MD&A tables are not tagged.
- **Filing metadata** (company, CIK, fiscal year, form, period end) is read
  from the filing's own Inline XBRL header: exact, and nothing typed by hand.

## Document context (`src/ingestion/document_context/`)

- **Sections (Items) are found from "Item N." headings,** skipping the
  table of contents, which repeats them.
- **Item 1A headings are classified by two rules:** a full sentence ending
  in "." is a risk, a short title is a category; bold italic vs plain bold
  agrees on this filing. When the rules disagree, the sentence rule wins
  (it describes what a risk heading is; italic is one filer's habit) and
  the heading is logged. Result: 5 categories, 28 risks.
- **Subsections, per Item:** one per risk factor in 1A, one per MD&A
  heading in 7, one per statement or Note in 8. A citation and
  `read_10k_subsection` can then name the exact unit.
- **Cross-references are found by pattern and resolved at indexing**
  (bonus 4): "Note 8", "Part I, Item 1A", "under the heading 'X'", kept
  only if the target exists in this filing. A reference to last year's
  report, or a chunk pointing at itself, is left out.
- **Following a reference is the agent's choice.** Each passage ends with
  "Refers to: Item 8, Note 8 – Income Taxes", the exact arguments for
  `read_10k_subsection`; a whole Item is listed first, then read.
  Appending every target automatically would bloat each result with text
  the question may not need.

## Chunking (`src/ingestion/chunking/`)

- **Embedding model `BAAI/bge-small-en-v1.5` (fastembed, local):** no extra
  API key, ~70 MB, fast on CPU. It reads at most 512 tokens and silently
  drops the rest, so chunk size follows it. Rejected nomic-embed (8,192
  tokens, but ~500 MB and slower).
- **One chunk per natural unit** (a risk factor, an MD&A topic, a Note);
  split only above 512 tokens, measured with the model's own tokenizer, at
  paragraphs, then sentences; a split table repeats its header row.
- **Every table is its own chunk, with its caption** ("(In millions)"), so
  a number never loses its unit.
- **Every chunk starts with a label line** ("Item 7 … > Gross Margin"),
  embedded with the text, so even a fragment says where it belongs.
- **No overlap between chunks.** Overlap repairs context cut mid-thought;
  here splits fall only at paragraph or sentence ends, each part carries
  its label line, and `read_10k_subsection` returns all parts of a unit in
  order. Overlap would only repeat text in search results.
- Result on this filing: 216 chunks, 71 of them tables.

## Vector store (`src/vector_db/`)

- **Qdrant in Docker Compose:** dense vectors, payload filters and
  ordering in one light container; its in-memory mode lets tests run
  without Docker. Rejected: Elasticsearch (RRF is paid), pgvector, Chroma.
- **A `VectorStore` interface in front of Qdrant;** only
  `qdrant_db_client.py` imports the Qdrant library.
- **Text and labels live in the payload,** so listing and reading a
  subsection are filter queries ordered by position, with no vector search.
- **The collection is named after the embedding model:** vectors from
  different models cannot be compared.
- **Stable ids (company + year + form + position); re-indexing embeds
  first, then deletes the filing's old chunks and writes the new ones.**
  Embedding is the slow step that can fail, and a failure there leaves the
  old index in place. A failure in Qdrant's own write, after the delete,
  would leave it empty or partial; then run `--reindex` again. Making the
  swap atomic (write a new collection, then switch an alias) is a next step.

## Tools (`src/tools/`, `prompts/tools/`)

- **Three 10-K tools, each one store call:** `search_10k` (by meaning,
  optionally within an Item), `list_10k_subsections` (the table of
  contents), `read_10k_subsection` (one whole unit, in order). Search
  returns fragments; listing and reading give complete risk factors,
  statements and Notes in filing order.
- **Titles match forgivingly but never by guess:** case, the curly
  apostrophe and a shortened start are accepted, as long as exactly one
  title matches and the start ends at a word boundary ("Note 1" is not
  "Note 10"). Otherwise the error says to list the titles first.
- **Every passage starts with a citation line** (filing, section path,
  pages) (bonus 2), so the model can cite each claim exactly.
- **A tool = schema in code + description in `prompts/tools/<name>.txt`.**
  The schema must match what `run()` accepts; the description is a prompt.
  One file per tool instead of the assignment's single
  `tool_descriptions.txt`, so no home-made section parser.
- **An explicit registry with on/off switches in `config.toml`;** an
  unknown name stops the program at startup. No auto-discovery.
- **The calculator parses arithmetic with `ast`, never `eval`:** the model
  writes the expression, so it must not be able to run code.

## Agent and LLM (`src/agent.py`, `src/llm_clients/`)

- **Retries are the Anthropic SDK's default: two, for rate limits,
  overload and network errors.** If a call still fails mid-question, the
  user gets "The model could not be reached ... Please try again" and the
  tool results gathered so far are lost. Answering from them, as the
  round and cost limits already do, is a next step.
- **Model `claude-opus-5-5` at effort `high`,** both in `config.toml`.
  Effort is raised from the model's default because answer quality is what
  is graded; the Models API confirms the effort is supported at startup.
- **A provider-neutral `LLMClient` interface;** only `anthropic_client.py`
  imports the SDK. Claude's earlier replies go back unchanged, because it
  checks its own reasoning blocks.
- **Tool schemas are sent with `strict: True`,** so tool input always
  matches the schema.
- **All results of one reply go back in one message;** splitting them
  teaches the model to stop calling tools in parallel.
- **Limits in `config.toml`:** at most 10 model replies with tools and
  $0.50 per question. At either limit that round's tools still run (they
  cost next to nothing; the limits are on model calls and money) and one
  closing reply reads their results and answers from everything
  gathered, marked as stopped early and saying what is missing. Returning
  only "Stopped" threw away everything found (query 2 used 7 of the 10
  rounds). The closing reply is paid for, so a question can pass the cost
  limit by about two replies' cost. The instruction is a note beside the
  results, since Claude Opus 5.5 rejects a forced tool choice.
- **Prompt caching on:** each round re-sends the prompt, tools and history;
  cached input costs 5% of the normal price.
- **Refusal fallback is a config switch,** since not every model has it.
- **Nothing fails mid-question:** a tool crash, an unknown tool, an API
  error, a refusal or a full disk becomes a message the model or the user
  can act on. Setup problems stop the program before any question is paid for.

## Monitoring and running

- **The agent emits events;** the CLI prints them, and a JSON-lines trace
  per question goes to `logs/traces/` with every tool's full input and
  result. A failing listener never costs the user the answer.
- **CLI step lines read like the assignment's example**
  (`[Tool: Document QA - Searching Risk Factors section for "..."]`); exact
  arguments stay in the trace.
- **Monitoring page on the standard library** (`src/dashboard.py`), bound
  to 127.0.0.1: it reads the traces and `config.toml`, so the agent does
  not change, and it shows whether each API key is set, never its value.
- **One launcher, `src/run_all.py`:** Qdrant up, index if empty, monitoring
  page, then questions. Starting Docker needs `--start-docker`, because
  starting containers on someone's machine should be asked for.
- **Indexing is also a separate command (`src/ingest.py`):** slow and run
  once per filing, while questions are fast and frequent.

## Code organisation and tests

- **Folders by pipeline stage:** `ingestion/` holds `parsing/`,
  `document_context/` and `chunking/`; then `vector_db/`, `tools/`,
  `llm_clients/`, `monitoring/`. The file names the assignment gives
  (`src/agent.py`, `src/main.py`, `src/tools/document_qa.py`,
  `prompts/system_prompt.txt`) stay, so a reviewer can compare. One
  concept per file.
- **Test-driven at two levels.** Outer: the expected answers were written
  by hand from the filing before any code (`tests/ground_truth.md`, the
  first commit), and the live query tests check against them. Inner: each
  module was built one behaviour at a time, failing test first, then the
  code to pass it. Reason: the answers are what is graded, so they were
  fixed first; and a test seen failing is known to test something.
- **Lint: `ruff check src tests`, with `ruff.toml`.** Only checks that
  find bugs (unused or undefined names, pycodestyle errors, import order);
  line length is not enforced. Reason: a reviewer running ruff unconfigured
  got 36 style findings and a wrong import order (`tomllib` sorted as
  third-party), none of them a bug.
- **Tests are flat, one file per module,** using the real filing plus small
  hand-written HTML for edge cases.
- **Live tests are opt-in (`pytest -m live`)** and check meaning, not exact
  wording, since the model phrases a correct answer differently each run.
  A plain `pytest` stays free and offline.
- **Retrieval for region, product and segment questions is measured, not
  assumed:** six such questions each find the right table in the top six,
  so no extra table-to-narrative links were built.

## Process

- **AI-assisted development stays visible:** `CLAUDE.md` (the working
  agreement), the clarity-review skill, the reviews recorded here and the
  Co-Authored-By lines show how the work was directed and checked.
- **Every reviewer finding is verified before acting on it;** Codex was
  wrong once (it said a risk in an earlier query 1 example was cited unread; the
  trace shows the read).
- **Submitted as a private GitHub repo** shared with the reviewers.

## How it evolved

Ideas that were decided early and later dropped, with the reason:

- **Hybrid BM25 + dense search:** planned from the start. Dense search
  alone missed the income statement for "research and development
  expense", but searching within Item 8 or reading the statement by title
  fixed it, so BM25 stayed a next step.
- **A cheap planner model plus a strong agent model, and an OpenAI
  adapter:** dropped. One prompt rule gives the plan; the interface still
  allows a second provider.
- **Jev (a third-party classifier) to check heading roles and tables:**
  built, measured, removed. It agreed with the rules on all 33 Item 1A
  headings in every run and caught only 10 of 15 shifted table rows, so
  it added an API key and code without changing any result.
- **Claude converting each table at indexing:** rejected. It varies
  between runs, costs per filing and needs its own checking; the next step
  if another filer's tables fail the XBRL test.
- **XBRL figures instead of parsed tables:** used as a test oracle only,
  since MD&A, which the queries need, is not tagged.
- **Fixed after the first Codex review:** repeated subsection titles,
  tools run in the last round for nothing, paid tests under a plain
  `pytest`, re-indexing that could leave an empty index, traces cut to 300
  characters.
- **Fixed after the final Codex review:** a bold total read as a header,
  rowspan labels in table bodies, a Note in last year's report resolved to
  this filing, a trace failure crashing the CLI.
- **Fixed after the pre-submission Claude review:** an Item sent as a number
  (8) crashed the 10-K tools; "Note 1" was ambiguous with Notes 10–14; a
  bad `config.toml` printed a traceback; no example showed the "not
  available" case.
- **Fixed after the second Claude review:** the "Apple Inc." line at the
  top of each statement page stretched the statement before onto it
  (income statement cited as pp. 32-33); setting types were not checked;
  hitting a limit discarded everything gathered instead of answering
  from it. This file was also rewritten from a dated log into the
  current design.

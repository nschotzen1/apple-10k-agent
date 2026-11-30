"""Command-line chat with the financial research agent.

    python src/main.py                      # ask questions until "exit"
    python src/main.py "What is ...?"       # answer one question and quit
    python src/main.py --help               # usage, without calling the model

Needs Qdrant running (docker compose up -d), the filing indexed
(python src/ingest.py data/apple_10k_2026.htm) and API keys in .env.
Each question is answered on its own, by design: the assignment asks for
single questions, not a chat with memory (see DECISIONS.md).
"""

import argparse
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from agent import Agent
from agent_events import AgentEvent, AnswerGiven, EventListener, ModelCalled, ToolCalled
from config import Settings, load_settings_or_exit
from llm_clients.anthropic_client import AnthropicClient, anthropic_sdk_client
from llm_clients.llm_client import LLMUnavailableError
from monitoring.trace_log import TraceLog
from tools.registry import build_tools
from tools.tavily_search import tavily_client_from_environment
from vector_db.connection import VectorStoreSetupError, connect_vector_store
from vector_db.qdrant_db_client import QdrantDbClient
from vector_db.vector_store import ChunkFilter

PROJECT_ROOT = Path(__file__).parent.parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "system_prompt.txt"
TRACE_DIRECTORY = PROJECT_ROOT / "logs" / "traces"
EXIT_WORDS = {"exit", "quit"}
# Short names for the 10-K Items the agent reads most, for the step lines.
# Item numbers and titles are fixed by the SEC's Form 10-K; any other Item
# is shown by number.
SECTION_NAMES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1C": "Cybersecurity",
    "3": "Legal Proceedings",
    "5": "Market for Common Equity",
    "7": "MD&A",
    "7A": "Market Risk",
    "8": "Financial Statements",
    "9A": "Controls and Procedures",
}


class SetupError(Exception):
    """Something the user must fix before asking questions; the message says what."""


def main(argv: list[str]) -> None:
    # Parsed before anything connects, so --help never reaches the model.
    question_words = _parse_arguments(argv).question
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv(PROJECT_ROOT / ".env")
    trace_log = TraceLog(TRACE_DIRECTORY)
    try:
        agent = build_agent(load_settings_or_exit(), listeners=[print_event, trace_log])
    except SetupError as error:
        sys.exit(f"Setup problem: {error}")

    if question_words:
        ask(agent, " ".join(question_words), trace_log)
        return
    print('Ask about Apple\'s latest 10-K. Type "exit" to quit.')
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in EXIT_WORDS:
            return
        if question:
            ask(agent, question, trace_log)


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask about Apple's latest 10-K. With no question, starts an interactive session."
    )
    parser.add_argument("question", nargs="*", help='One question to answer and quit, e.g. "What was R&D in 2026?"')
    return parser.parse_args(argv)


def ask(agent: Agent, question: str, trace_log: TraceLog) -> None:
    print("[Agent processing...]")
    agent.answer(question)  # print_event shows each step and the answer
    if trace_log.current_path is None:
        # The agent logged why; the answer above is still complete.
        print("[Trace: not written, see the error above]")
    else:
        print(f"[Trace: {trace_log.current_path.relative_to(PROJECT_ROOT)}]")


def build_agent(settings: Settings, listeners: list[EventListener]) -> Agent:
    """Wire the agent from config.toml and .env; SetupError says what is missing."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        # The SDK would only fail at the first question, with a vaguer error.
        raise SetupError("ANTHROPIC_API_KEY is not set; copy .env.example to .env and add it.")
    vector_store = _connect_vector_store(settings)
    llm_client = AnthropicClient(
        anthropic_sdk_client(),
        model=settings.agent.model,
        effort=settings.agent.effort,
        refusal_fallback=settings.agent.refusal_fallback,
    )
    try:
        llm_client.check_model_supports_effort()
    except (LLMUnavailableError, ValueError) as error:
        raise SetupError(str(error)) from error
    try:
        tools = build_tools(settings.tools.enabled, vector_store, tavily_client_from_environment())
    except ValueError as error:  # an unknown tool name in config.toml
        raise SetupError(str(error)) from error
    return Agent(llm_client, tools, load_system_prompt(date.today()), settings.agent, listeners)


def _connect_vector_store(settings: Settings) -> QdrantDbClient:
    try:
        vector_store, _ = connect_vector_store(settings.vector_db.qdrant_url, settings.embedding.model)
    except VectorStoreSetupError as error:
        raise SetupError(str(error)) from error
    if not vector_store.list_chunks(ChunkFilter()):
        raise SetupError("the index is empty. Run: python src/ingest.py data/apple_10k_2026.htm")
    return vector_store


def load_system_prompt(today: date) -> str:
    # The date lets the model judge how current a web figure is.
    return SYSTEM_PROMPT_PATH.read_text().replace("{today}", today.isoformat())


def print_event(event: AgentEvent) -> None:
    description = describe_event(event)
    if description:
        print(description)


def describe_event(event: AgentEvent) -> str | None:
    """One line per step, like the assignment's "[Tool: Document QA - ...]" example."""
    if isinstance(event, ModelCalled) and event.stop_reason == "tool_use" and event.text:
        return f"[Agent] {event.text.strip()}"
    if isinstance(event, ToolCalled):
        line = f"[Tool: {_tool_step(event.name, event.input)}]"
        return f"{line} failed: {event.result}" if event.is_error else line
    if isinstance(event, AnswerGiven):
        usage = event.total_usage
        uncached_input = usage.input_tokens + usage.cache_creation_input_tokens
        return (
            f"\n{event.text}\n\n"
            f"[Cost ${event.total_cost_usd:.2f} | input {uncached_input:,} + cached "
            f"{usage.cache_read_input_tokens:,} tokens | output {usage.output_tokens:,} tokens]"
        )
    return None


def _tool_step(name: str, tool_input: dict) -> str:
    """The step in words, e.g. 'Document QA - Searching Risk Factors section for "..."'."""
    # .get: the model may send unexpected input; that falls back to the raw form.
    query, item = tool_input.get("query"), tool_input.get("item")
    if name == "search_10k" and query:
        where = f"{_section_name(item)} section" if item else "the 10-K"
        return f'Document QA - Searching {where} for "{query}"'
    if name == "list_10k_subsections" and item:
        return f"Document QA - Listing the topics in {_section_name(item)}"
    if name == "read_10k_subsection" and item and tool_input.get("subsection"):
        return f"Document QA - Reading {_section_name(item)} > {tool_input['subsection']}"
    if name == "tavily_search" and query:
        return f'Web Search - "{query}"'
    if name == "calculator" and tool_input.get("expression"):
        return f"Calculator - {tool_input['expression']}"
    arguments = ", ".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in tool_input.items())
    return f"{name} - {arguments}"


def _section_name(item: str | int) -> str:
    # str(): the model sometimes sends an Item number as a number (8).
    number = str(item).strip().upper().removeprefix("ITEM").strip()
    return SECTION_NAMES.get(number, f"Item {number}")


if __name__ == "__main__":
    main(sys.argv[1:])

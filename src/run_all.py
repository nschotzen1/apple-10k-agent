"""Start everything with one command: database, index, monitoring page, then questions.

    python src/run_all.py                    # Qdrant must already be running
    python src/run_all.py --start-docker     # start Qdrant with docker compose if needed
    python src/run_all.py --reindex          # rebuild the index even if it exists

Steps, in order (each needs the one before): Qdrant is up -> the filing is
indexed (only if the index is empty) -> the monitoring page starts and
opens in the browser -> the question prompt. "exit" stops it all.
"""

import argparse
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from dotenv import load_dotenv

import main as cli
from config import Settings, load_settings_or_exit
from dashboard import DEFAULT_PORT, DEFAULT_TRACES, DashboardServer
from ingest import ingest_filing
from vector_db.connection import VectorStoreSetupError, connect_vector_store
from vector_db.embeddings import EmbeddingModel
from vector_db.qdrant_db_client import QdrantDbClient
from vector_db.vector_store import ChunkFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILING_PATH = PROJECT_ROOT / "data" / "apple_10k_2026.htm"
# The SEC's id for this filing (README, Setup); it is not inside the document.
ACCESSION_NUMBER = "0000320193-26-000026"
# A fresh Qdrant container is ready in a few seconds; a first run that
# pulls the image can take longer, so wait up to a minute, checking each second.
QDRANT_READY_CHECKS = 60
SECONDS_BETWEEN_CHECKS = 1


def main(argv: list[str]) -> None:
    arguments = _parse_arguments(argv)
    load_dotenv(PROJECT_ROOT / ".env")
    settings = load_settings_or_exit()

    ensure_qdrant(settings.vector_db.qdrant_url, arguments.start_docker)
    index_if_needed(settings, arguments.reindex)

    try:
        server = DashboardServer(arguments.port, DEFAULT_TRACES, settings, dict(os.environ))
    except OSError as error:
        sys.exit(f"Cannot start the monitoring page on port {arguments.port} ({error}). "
                 "Is it already running? Choose another with --port.")
    # A daemon thread: if the process is killed, the page goes with it.
    threading.Thread(target=server.serve_forever, daemon=True).start()
    page_url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Monitoring page: {page_url}")
    webbrowser.open(page_url)
    try:
        cli.main([])
    finally:
        server.shutdown()
        server.server_close()


def ensure_qdrant(qdrant_url: str, start_docker: bool) -> None:
    if qdrant_is_up(qdrant_url):
        return
    if not start_docker:
        sys.exit(f"Qdrant is not running at {qdrant_url}. Start it with: docker compose up -d "
                 "(or run again with --start-docker to let this script start it).")
    # flush: Docker writes straight to the terminal; without it, this line
    # could appear after Docker's own output.
    print("Starting Qdrant (docker compose up -d)...", flush=True)
    _run_docker_compose()
    for _ in range(QDRANT_READY_CHECKS):
        if qdrant_is_up(qdrant_url):
            return
        time.sleep(SECONDS_BETWEEN_CHECKS)
    sys.exit(f"Qdrant started but is not ready at {qdrant_url} after {QDRANT_READY_CHECKS} s; "
             "check: docker compose logs qdrant")


def qdrant_is_up(qdrant_url: str) -> bool:
    # /readyz answers 200 once Qdrant can serve requests.
    try:
        with urllib.request.urlopen(f"{qdrant_url}/readyz", timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _run_docker_compose() -> None:
    try:
        # cwd: docker-compose.yml is at the project root.
        subprocess.run(["docker", "compose", "up", "-d"], cwd=PROJECT_ROOT, check=True)
    except FileNotFoundError:
        sys.exit("Docker is not installed (or not on PATH); install it, or start Qdrant another way.")
    except subprocess.CalledProcessError as error:
        sys.exit(f"docker compose up -d failed (exit code {error.returncode}); is Docker running?")


def index_if_needed(settings: Settings, reindex: bool) -> None:
    try:
        vector_store, embedding_model = connect_vector_store(settings.vector_db.qdrant_url, settings.embedding.model)
    except VectorStoreSetupError as error:
        sys.exit(f"Setup problem: {error}")
    if vector_store.list_chunks(ChunkFilter()) and not reindex:
        print("Index found; skipping indexing (--reindex to rebuild).")
        return
    print("Indexing the filing (about 25 s)...")
    _index_filing(vector_store, embedding_model)


def _index_filing(vector_store: QdrantDbClient, embedding_model: EmbeddingModel) -> None:
    summary = ingest_filing(FILING_PATH.read_bytes(), vector_store, embedding_model, ACCESSION_NUMBER)
    print(f"Indexed {summary.chunk_count} chunks ({summary.table_chunk_count} tables).")


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start Qdrant, the index, the monitoring page, then ask questions.")
    parser.add_argument("--start-docker", action="store_true", help="start Qdrant with docker compose if it is not running")
    parser.add_argument("--reindex", action="store_true", help="rebuild the index even if it already exists")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"monitoring page port (default {DEFAULT_PORT})")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(sys.argv[1:])

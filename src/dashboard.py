"""A local, read-only page for watching the agent: setup, questions, every step, cost and latency.

    python src/dashboard.py                      # live: the CLI's traces
    python src/dashboard.py --traces examples    # the two saved example runs

Then open http://127.0.0.1:8765 next to the CLI; a question being answered
appears step by step. It reads the trace files and config.toml only, so it
never calls a model or spends money. Standard library only: a page for
watching the agent is no reason for a new dependency.
"""

import argparse
import json
import os
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

from config import Settings, load_settings_or_exit
from monitoring.trace_summary import describe_setup, question_timeline, read_trace, summarize_question, summarize_traces

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAGE_PATH = Path(__file__).resolve().parent / "monitoring" / "dashboard.html"
DEFAULT_TRACES = PROJECT_ROOT / "logs" / "traces"
# Above 8000, where development servers usually sit, to avoid clashes.
DEFAULT_PORT = 8765


class DashboardServer(ThreadingHTTPServer):
    # Threading: a slow request (a large trace) does not hold up the
    # page's next refresh.
    def __init__(self, port: int, trace_directory: Path, settings: Settings, environment: dict[str, str]):
        # 127.0.0.1 only: traces hold full tool results, not for the network.
        super().__init__(("127.0.0.1", port), DashboardRequestHandler)
        self.trace_directory = trace_directory
        self.setup = describe_setup(settings, environment)


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE_PATH.read_bytes())
        elif url.path == "/api/overview":
            overview = summarize_traces(self.server.trace_directory, datetime.now().astimezone())
            self._send_json({"setup": self.server.setup, "traces_folder": str(self.server.trace_directory), **overview})
        elif url.path == "/api/question":
            self._send_question(parse_qs(url.query).get("id", [""])[0])
        else:
            self._send(404, "text/plain", b"Not found")

    def _send_question(self, question_id: str) -> None:
        # Looked up among the folder's own files, never joined into a path,
        # so an id like "../config" cannot reach anything outside it.
        paths = {path.stem: path for path in self.server.trace_directory.glob("*.jsonl")}
        events = read_trace(paths[question_id]) if question_id in paths else []
        if not events:
            self._send(404, "text/plain", b"No such question")
            return
        summary = summarize_question(events, datetime.now().astimezone())
        self._send_json({"summary": summary, "timeline": question_timeline(events)})

    def _send_json(self, data: dict) -> None:
        self._send(200, "application/json", json.dumps(data, ensure_ascii=False).encode())

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        # The page polls every 2 seconds; logging each request would bury
        # the console.
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch the agent: setup, questions, steps, cost and latency.")
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES, help="folder of trace files (default: logs/traces)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    arguments = parser.parse_args()
    load_dotenv()  # only to show whether each API key is set
    server = DashboardServer(arguments.port, arguments.traces.resolve(), load_settings_or_exit(), dict(os.environ))
    print(f"Dashboard on http://127.0.0.1:{arguments.port} (reading {arguments.traces}); Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

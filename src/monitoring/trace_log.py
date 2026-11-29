"""An event listener that writes each question's events to its own file.

One JSON object per line (JSON Lines), so a trace can be read with any
text tool, compared between runs, or loaded into a dashboard later. Files
are named <time>_<question id>.jsonl and sort by time.
"""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from agent_events import AgentEvent, QuestionAsked


class TraceLog:
    def __init__(self, directory: Path):
        self._directory = directory
        self.current_path: Path | None = None

    def __call__(self, event: AgentEvent) -> None:
        now = datetime.now().astimezone()
        if isinstance(event, QuestionAsked):
            # Cleared first: if the folder cannot be made, the CLI must not
            # point at the previous question's file.
            self.current_path = None
            self._directory.mkdir(parents=True, exist_ok=True)
            self.current_path = self._directory / f"{now:%Y%m%d-%H%M%S}_{event.question_id}.jsonl"
        record = {"event": type(event).__name__, "time": now.isoformat(), **asdict(event)}
        with self.current_path.open("a", encoding="utf-8") as trace_file:
            trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")

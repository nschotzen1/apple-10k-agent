"""What every agent tool provides, and where its description comes from.

The model sees a tool as a name, an input schema and a description. The
schema lives in the tool's code because it must match what run() accepts;
the description is a prompt, so it lives in prompts/tools/<name>.txt.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

TOOL_DESCRIPTIONS_DIR = Path(__file__).parent.parent.parent / "prompts" / "tools"


@dataclass(frozen=True)
class ToolResult:
    # Text the model reads: the answer, with its citation, or what went wrong.
    content: str
    # True sends the result back as an error, so the model can say the data
    # is unavailable or retry, instead of the agent crashing.
    is_error: bool = False


class Tool(Protocol):
    name: str
    description: str
    input_schema: dict

    def run(self, tool_input: dict) -> ToolResult: ...


def load_tool_description(tool_name: str) -> str:
    return (TOOL_DESCRIPTIONS_DIR / f"{tool_name}.txt").read_text().strip()

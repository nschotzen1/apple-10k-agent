"""Shared test setup.

Loads API keys from .env so `pytest -m live` works without exporting them
in the shell. Tests that call paid APIs are marked `live` and excluded by
default (pytest.ini), so a plain `pytest` never spends money.
"""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

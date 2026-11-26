import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from config import load_settings
from dashboard import DashboardServer

EXAMPLE_TRACE = Path(__file__).parent.parent / "examples" / "query_1_trace.jsonl"
SECRET_KEYS = {"ANTHROPIC_API_KEY": "sk-ant-secret", "TAVILY_API_KEY": "tvly-secret"}


@pytest.fixture
def base_url(tmp_path):
    (tmp_path / "20261126-222403_7d3a04bb.jsonl").write_bytes(EXAMPLE_TRACE.read_bytes())
    server = DashboardServer(0, tmp_path, load_settings(), SECRET_KEYS)  # port 0: any free port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url: str) -> tuple[int, str, str]:
    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.headers["Content-Type"], response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.headers["Content-Type"], error.read().decode()


def test_page_is_served(base_url):
    status, content_type, body = get(base_url + "/")

    assert status == 200
    assert content_type.startswith("text/html")
    assert "<title>" in body


def test_overview_has_setup_and_questions(base_url):
    status, content_type, body = get(base_url + "/api/overview")
    overview = json.loads(body)

    assert status == 200
    assert content_type == "application/json"
    assert overview["setup"]["agent"]["model"] == "claude-opus-5-5"
    assert overview["questions"][0]["id"] == "20261126-222403_7d3a04bb"
    assert overview["questions"][0]["status"] == "answered"
    assert overview["totals"]["questions"] == 1


def test_overview_never_contains_a_key_value(base_url):
    _, _, body = get(base_url + "/api/overview")

    assert "secret" not in body


def test_question_detail_has_its_full_timeline(base_url):
    status, _, body = get(base_url + "/api/question?id=20261126-222403_7d3a04bb")
    detail = json.loads(body)

    assert status == 200
    assert detail["summary"]["status"] == "answered"
    assert detail["timeline"][0]["event"] == "QuestionAsked"
    assert any(item["event"] == "ToolCalled" and item["result"] for item in detail["timeline"])


@pytest.mark.parametrize("question_id", ["missing", "../config", "..%2F..%2Fconfig"])
def test_unknown_question_or_path_outside_the_folder_is_not_found(base_url, question_id):
    status, _, _ = get(base_url + f"/api/question?id={question_id}")

    assert status == 404


def test_unknown_address_is_not_found(base_url):
    status, _, _ = get(base_url + "/.env")

    assert status == 404

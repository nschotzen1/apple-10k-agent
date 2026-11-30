import urllib.error
import urllib.request

import pytest

import run_all


class FakeStore:
    def __init__(self, chunk_count: int):
        self.chunk_count = chunk_count

    def list_chunks(self, chunk_filter):
        return ["chunk"] * self.chunk_count


# --- Qdrant must be up ---


def test_qdrant_down_without_the_flag_says_how_to_start_it(monkeypatch):
    monkeypatch.setattr(run_all, "qdrant_is_up", lambda url: False)
    monkeypatch.setattr(run_all, "_run_docker_compose", lambda: pytest.fail("must not start Docker unasked"))

    with pytest.raises(SystemExit) as exit_info:
        run_all.ensure_qdrant("http://localhost:6333", start_docker=False)

    assert "docker compose up -d" in str(exit_info.value)
    assert "--start-docker" in str(exit_info.value)


def test_qdrant_down_with_the_flag_starts_docker_and_waits_until_ready(monkeypatch):
    answers = iter([False, False, False, True])  # down, then ready on the third wait
    started = []
    monkeypatch.setattr(run_all, "qdrant_is_up", lambda url: next(answers))
    monkeypatch.setattr(run_all, "_run_docker_compose", lambda: started.append(True))
    monkeypatch.setattr(run_all.time, "sleep", lambda seconds: None)

    run_all.ensure_qdrant("http://localhost:6333", start_docker=True)

    assert started == [True]


def test_qdrant_that_never_becomes_ready_stops_with_a_message(monkeypatch):
    monkeypatch.setattr(run_all, "qdrant_is_up", lambda url: False)
    monkeypatch.setattr(run_all, "_run_docker_compose", lambda: None)
    monkeypatch.setattr(run_all.time, "sleep", lambda seconds: None)

    with pytest.raises(SystemExit) as exit_info:
        run_all.ensure_qdrant("http://localhost:6333", start_docker=True)

    assert "not ready" in str(exit_info.value)


def test_missing_docker_is_named_in_the_message(monkeypatch):
    def no_docker(*arguments, **keywords):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(run_all, "qdrant_is_up", lambda url: False)
    monkeypatch.setattr(run_all.subprocess, "run", no_docker)

    with pytest.raises(SystemExit) as exit_info:
        run_all.ensure_qdrant("http://localhost:6333", start_docker=True)

    assert "Docker is not installed" in str(exit_info.value)


def test_unreachable_address_is_not_up():
    # Port 9 (discard) has nothing listening on a normal machine.
    assert run_all.qdrant_is_up("http://127.0.0.1:9") is False


# --- Index only when needed ---


@pytest.mark.parametrize(
    ("chunks_stored", "reindex", "should_index"),
    [(0, False, True), (216, False, False), (216, True, True)],
)
def test_filing_is_indexed_only_when_empty_or_asked(monkeypatch, chunks_stored, reindex, should_index):
    indexed = []
    monkeypatch.setattr(run_all, "connect_vector_store", lambda url, model: (FakeStore(chunks_stored), "model"))
    monkeypatch.setattr(run_all, "_index_filing", lambda store, model: indexed.append(True))

    run_all.index_if_needed(run_all.load_settings_or_exit(), reindex)

    assert indexed == ([True] if should_index else [])


# --- Monitoring page, then questions ---


def test_page_runs_while_questions_are_asked_and_stops_after(monkeypatch, capsys):
    monkeypatch.setattr(run_all, "ensure_qdrant", lambda url, start_docker: None)
    monkeypatch.setattr(run_all, "index_if_needed", lambda settings, reindex: None)
    monkeypatch.setattr(run_all.webbrowser, "open", lambda url: None)
    page_status_during_questions = []

    def ask_questions(argv):
        url = capsys.readouterr().out.split("Monitoring page: ")[1].split()[0]
        page_status_during_questions.append((url, urllib.request.urlopen(url).status))

    monkeypatch.setattr(run_all.cli, "main", ask_questions)

    run_all.main(["--port", "0"])

    url, status = page_status_during_questions[0]
    assert status == 200
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url, timeout=1)


def test_busy_port_stops_with_a_message(monkeypatch):
    monkeypatch.setattr(run_all, "ensure_qdrant", lambda url, start_docker: None)
    monkeypatch.setattr(run_all, "index_if_needed", lambda settings, reindex: None)

    def busy(*arguments):
        raise OSError("Address already in use")

    monkeypatch.setattr(run_all, "DashboardServer", busy)

    with pytest.raises(SystemExit) as exit_info:
        run_all.main(["--port", "8765"])

    assert "--port" in str(exit_info.value)

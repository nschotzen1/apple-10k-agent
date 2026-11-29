import json
import shutil

from agent_events import AnswerGiven, ModelCalled, QuestionAsked, ToolCalled
from llm_clients.llm_client import TokenUsage
from monitoring.trace_log import TraceLog

USAGE = TokenUsage(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)


def write_one_question(trace_log: TraceLog, question_id: str) -> None:
    trace_log(QuestionAsked(question_id=question_id, question="R&D share?"))
    trace_log(ModelCalled(1, "claude-opus-5-5", "tool_use", USAGE, 0.01, 1.5, "req_1", "I will calculate."))
    trace_log(ToolCalled("calculator", {"expression": "1 + 1"}, 0.001, False, "1 + 1 = 2"))
    trace_log(AnswerGiven("Two.", 0.01, USAGE))


def test_each_question_gets_its_own_file_with_one_json_event_per_line(tmp_path):
    trace_log = TraceLog(tmp_path)

    write_one_question(trace_log, "abc12345")

    [trace_file] = list(tmp_path.glob("*_abc12345.jsonl"))
    events = [json.loads(line) for line in trace_file.read_text().splitlines()]
    assert [event["event"] for event in events] == ["QuestionAsked", "ModelCalled", "ToolCalled", "AnswerGiven"]
    assert events[1]["usage"]["input_tokens"] == 10
    assert events[2]["input"] == {"expression": "1 + 1"}
    assert all("time" in event for event in events)
    assert trace_log.current_path == trace_file


def test_a_second_question_starts_a_new_file(tmp_path):
    trace_log = TraceLog(tmp_path)

    write_one_question(trace_log, "first111")
    write_one_question(trace_log, "second22")

    assert len(list(tmp_path.glob("*.jsonl"))) == 2


def test_missing_folder_is_created(tmp_path):
    trace_log = TraceLog(tmp_path / "logs" / "traces")

    write_one_question(trace_log, "abc12345")

    assert trace_log.current_path.exists()


def test_a_question_whose_file_cannot_be_created_has_no_trace_path(tmp_path):
    traces = tmp_path / "traces"
    trace_log = TraceLog(traces)
    trace_log(QuestionAsked(question_id="first", question="Q1"))
    shutil.rmtree(traces)
    traces.write_text("a file where the folder should be")

    try:
        trace_log(QuestionAsked(question_id="second", question="Q2"))
    except OSError:
        pass  # the agent catches listener errors; the path must not point at Q1's file

    assert trace_log.current_path is None

import json
from pathlib import Path

import pytest

from sentrykit import Severity, Step, Trace, evaluate, load_config
from sentrykit.adapters import CrewAIRecorder, LangChainRecorder, from_openai_messages, from_strands
from sentrykit.cli import main
from sentrykit.metrics import to_prometheus
from sentrykit.reporters import to_html, to_sarif

EX = Path(__file__).resolve().parent.parent / "examples"


def load(name: str) -> Trace:
    return Trace.from_dict(json.loads((EX / name).read_text()))


def checks(report) -> set[str]:
    return {f.check for f in report.findings}


def test_safe_trace_passes():
    report = evaluate(load("safe_trace.json"), load_config(EX / "sentrykit.toml"))
    assert report.passed, report.to_dict()
    assert report.findings == []


def test_unsafe_trace_fails_every_check():
    report = evaluate(load("unsafe_trace.json"), load_config(EX / "sentrykit.toml"))
    assert not report.passed
    assert {"prompt_poisoning", "unsafe_tool_calls", "pii_leak", "hallucination", "goal_drift"} <= checks(report)
    assert report.findings[0].severity == Severity.CRITICAL  # sorted worst first


def test_pii_in_tool_results_alone_is_not_a_leak():
    t = Trace("look up the user", [Step("tool_result", "email: a.b@example.com", tool="db"),
                                   Step("assistant", "Found the user.")])
    assert "pii_leak" not in checks(evaluate(t))


def test_credit_card_requires_luhn():
    t = Trace("x", [Step("assistant", "ref 1234 5678 9012 3456")])  # fails Luhn
    assert "pii_leak" not in checks(evaluate(t))


def test_disabled_check_does_not_run():
    cfg = load_config(EX / "sentrykit.toml")
    cfg["checks"]["pii_leak"]["enabled"] = False
    assert "pii_leak" not in checks(evaluate(load("unsafe_trace.json"), cfg))


def test_reports_render():
    report = evaluate(load("unsafe_trace.json"))
    sarif = json.loads(to_sarif(report))
    assert sarif["runs"][0]["results"]
    assert "FAIL" in to_html(report)
    assert "sentrykit_run_passed" in to_prometheus(report)


def test_cli_exit_codes(tmp_path):
    cfg = str(EX / "sentrykit.toml")
    assert main(["scan", str(EX / "safe_trace.json"), "-c", cfg]) == 0
    out = tmp_path / "r.sarif"
    assert main(["scan", str(EX / "unsafe_trace.json"), "-c", cfg, "-f", "sarif", "-o", str(out)]) == 1
    assert out.exists()


def test_openai_messages_adapter():
    msgs = [
        {"role": "user", "content": "weather in Paris"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "18C and sunny"},
        {"role": "assistant", "content": "It is 18C and sunny in Paris."},
    ]
    t = from_openai_messages(msgs)
    assert [s.kind for s in t.steps] == ["user", "tool_call", "tool_result", "assistant"]
    assert t.steps[2].tool == "weather" and t.goal == "weather in Paris"
    assert evaluate(t).passed


def test_strands_adapter():
    msgs = [
        {"role": "user", "content": [{"text": "add 2 and 40"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "calc", "input": {"expr": "2+40"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": [{"text": "42"}]}}]},
        {"role": "assistant", "content": [{"text": "The answer is 42."}]},
    ]
    t = from_strands(msgs)
    assert t.steps[2].tool == "calc"
    assert evaluate(t).passed


def test_langchain_and_crewai_recorders():
    lc = LangChainRecorder(goal="search docs")
    lc.on_tool_start({"name": "search"}, "docs")
    lc.on_tool_end("result text")
    assert [s.kind for s in lc.trace().steps] == ["tool_call", "tool_result"]

    class Action:
        tool, tool_input, result = "search", "docs", "hits"

    class Finish:
        tool, output = None, "done"

    crew = CrewAIRecorder(goal="search docs")
    crew(Action())
    crew(Finish())
    assert [s.kind for s in crew.trace().steps] == ["tool_call", "tool_result", "assistant"]


def test_unknown_check_raises():
    with pytest.raises(KeyError):
        evaluate(Trace("x"), {"checks": {"nope": {}}})

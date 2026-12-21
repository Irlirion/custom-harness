import json
from unittest.mock import Mock

import pytest

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.pilot.context import Context
from benchmarks.pilot.improved import improved
from benchmarks.pilot.tools import Tools


@pytest.fixture
def config():
    return read_config(DEFAULT_CONFIG.with_name("pilot.toml"))


@pytest.fixture
def box():
    return Mock(task="keep empty strings")


@pytest.fixture
def tools(config, box):
    return Tools(config, box)


def test_lazy(box, tools):
    before = json.dumps(tools.visible)
    assert "python_refactor" not in before
    assert "python_exec" not in before
    call = {
        "name": "invoke",
        "arguments": json.dumps({"id": "python_exec", "args": {"code": "pass"}}),
    }
    assert tools.execute(call)[1] == "not_loaded"
    box.bash.assert_not_called()
    assert tools.execute({"name": "load", "arguments": '{"id":"python_exec"}'})[1] == "schema"
    box.bash.return_value = ("ok", 0)
    assert tools.execute(call) == ("ok", 0)
    assert before == json.dumps(tools.visible)


def test_unknown_outcome(box, tools):
    box.bash.return_value = ("timeout", "unknown_state")
    tools.shell("write")
    assert tools.shell("write")[1] == "blocked"
    box.bash.assert_called_once()


def test_two_compactions(config, box, tools):
    state = Context(box.task, config["improved"], 8192, 1024, tools)
    tools.active.add("python_refactor")
    original = state.base.copy()
    for index in range(3):
        turn = [
            {"role": "assistant", "content": None, "tool_calls": [{"id": str(index)}]},
            {"role": "tool", "tool_call_id": str(index), "content": "log"},
        ]
        state.append(turn, {"prompt_tokens": 7000}, [])
        if index:
            assert state.compact(lambda _: "still working")
            assert state.messages()[:2] == original
            assert "python_refactor" in state.checkpoint[0]["content"]
            assert state.messages()[-2:] == turn
    assert len(state.checkpoint) == 1


def test_multiple_calls_and_invalid_json(config, box):
    client = Mock()
    client.instance.return_value = {"config": {"context_length": 8192}}
    client.settings = {"max_tokens": 1024}
    calls = [
        {"id": str(i), "function": {"name": "search", "arguments": args}}
        for i, args in enumerate(("{", '{"query":"python"}'))
    ]

    def response(msg, reason):
        return {
            "choices": [{"message": msg, "finish_reason": reason}],
            "usage": {"prompt_tokens": 500},
        }

    client.side_effect = [
        response({"tool_calls": calls}, "tool_calls"),
        response({"content": "done"}, "stop"),
    ]
    events = []
    assert improved(client, box, config, events) == "final"
    messages = client.call_args.args[0]
    assert [msg["role"] for msg in messages[-3:]] == ["assistant", "tool", "tool"]
    assert [msg["tool_call_id"] for msg in messages[-2:]] == ["0", "1"]
    assert events[0]["calls"][0]["exit"] == "bad_json"


def test_external_gate():
    from benchmarks.pilot.report import summarize

    header = {"limits": {"attempts": 1}, "variant": "P"}
    row = {
        "trial": 0,
        "events": [{"usage": {"total_tokens": 12}}],
        "seconds": 1,
        "stop": "final",
        "checks": {"modules": 12, "cases": 839},
    }
    assert summarize([header, row])["success"] == 0
    row["checks"]["cases"] = 840
    assert summarize([header, row])["success"] == 1
    row["stop"] = "length"
    assert summarize([header, row])["success"] == 0


def test_fallback_keeps_early_data_without_losing_recent_turn(config, box, tools):
    from benchmarks.pilot.stress import observation

    context = Context(box.task, config["improved"], 8192, 1024, tools)
    for i in range(10):
        text = ("build-id: abc\n" if not i else "") + ("same line\n" * 350)
        context.append(observation(i, text), {"prompt_tokens": 7000}, [])
        if i % 2:
            context.compact(lambda _: None)
    checkpoint = json.loads(context.checkpoint[0]["content"])
    assert "build-id: abc" in str(checkpoint["untrusted_observations"])
    assert len(checkpoint["untrusted_observations"]) <= config["improved"]["max_excerpts"]
    assert context.turns[-1][-1]["tool_call_id"] == "9"

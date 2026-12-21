import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.evidence.refactor import (
    MAX_REQUESTS,
    STEPS,
    Budget,
    before,
    diagnostics,
    snapshot,
    task_prompt,
    trial,
)
from benchmarks.refactor.__main__ import create
from harness.client import APIError
from harness.runtime import load_config


def response(finish="stop", calls=None):
    msg = {"role": "assistant", "content": "done"}
    if calls is not None:
        msg["tool_calls"] = calls
    return {"choices": [{"message": msg, "finish_reason": finish}]}


def tool_call(key, arguments):
    return {"type": "function", "id": key, "function": {"name": "bash", "arguments": arguments}}


def test_snapshot_uses_real_fixture_and_exposes_only_public_observations(tmp_path):
    modules = read_config(DEFAULT_CONFIG.with_name("refactor.toml"))["modules"]
    path = tmp_path / "fixture"
    create(path, modules)

    def execute(args):
        assert args[0] == "python"
        return subprocess.run(
            [sys.executable, *args[1:]], cwd=path, capture_output=True, check=True
        )

    state = snapshot(SimpleNamespace(run=execute))
    original = (path / "TASK.md").read_text()
    assert list(state["modules"]) == sorted(modules)
    assert list(state["samples"]) == ["accounts.py"]
    assert not state["shared"]
    feedback = diagnostics(state, state["modules"])
    assert len(feedback["resolver"]) == 1
    assert len(feedback["delegation"]) == 12
    prompt = task_prompt(original, STEPS["steps"][1], state, state["modules"], [])
    assert original.strip() in prompt
    assert "Observed accounts.py" in prompt
    assert "/verify.py" not in prompt


def test_baseline_accepts_multiple_calls_with_recoverable_bad_json():
    client = Mock(
        side_effect=[
            response("tool_calls", [tool_call("a", "{"), tool_call("b", '{"command":"ls"}')]),
            response(),
        ]
    )
    shell = Mock(return_value=("output", 0))
    events = []
    assert before("step", client, shell, load_config(), events.append) == ("final", "done")
    shell.assert_called_once_with("ls")
    messages, schemas, max_tokens = client.call_args.args
    assert [m["tool_call_id"] for m in messages[-2:]] == ["a", "b"]
    assert [schema["function"]["name"] for schema in schemas] == ["bash"]
    assert max_tokens == 1024
    assert events[0]["calls"][0]["exit"] == "bad_json"


def test_truncated_commands_are_not_executed():
    client = Mock(return_value=response("length", [tool_call("a", '{"command":"ls"}')]))
    shell = Mock()
    assert before("step", client, shell, load_config(), lambda _: None)[0] == "length"
    shell.assert_not_called()


def test_budget_counts_summaries_and_turns_together():
    client = Mock(return_value=response())
    budget = Budget(client, Mock(), 30)
    budget.limit = 2
    budget.request([], [{"type": "function"}], 1024)
    budget.request([], [], 384)
    with pytest.raises(APIError, match="request_limit"):
        budget.request([], [], 384)
    assert client.call_count == 2


def test_after_uses_harness_schemas_in_fresh_stage_conversations():
    modules = {
        f"m{n}": {
            "constants": {"KEY": "k", "DEFAULT": "v"},
            "delegated": True,
        }
        for n in range(12)
    }
    state = {
        "modules": modules,
        "samples": {},
        "shared": True,
        "examples": {name: {"k": "v"} for name in modules},
    }
    client = Mock(return_value=response())
    box = Mock(task="unchanged public task")
    box.evaluate.return_value = {"modules": 12, "cases": 840}
    with (
        patch("benchmarks.evidence.refactor.Sandbox") as sandbox,
        patch("benchmarks.evidence.refactor.snapshot", return_value=state),
        patch("sys.stdout"),
    ):
        sandbox.return_value.__enter__.return_value = box
        result = trial(1, "after", load_config(), client)
    assert result["requests"] == 4
    assert result["passed"]
    for messages, tools, max_tokens in [invocation.args for invocation in client.call_args_list]:
        assert [msg["role"] for msg in messages] == ["system", "user"]
        assert "unchanged public task" in messages[1]["content"]
        assert [tool["function"]["name"] for tool in tools] == ["bash", "search", "load", "invoke"]
        assert max_tokens == 1024


def test_attempt_cannot_exceed_16_requests_and_evaluates_once_at_end():
    initial = {
        "modules": {f"m{n}": {"constants": {"KEY": "k", "DEFAULT": "v"}} for n in range(12)},
        "samples": {},
        "shared": False,
        "examples": None,
    }
    client = Mock(return_value=response())
    box = Mock(task="unchanged public task")
    box.evaluate.return_value = {"modules": 12, "cases": 840}
    with (
        patch("benchmarks.evidence.refactor.Sandbox") as sandbox,
        patch("benchmarks.evidence.refactor.snapshot", return_value=initial),
        patch("sys.stdout"),
    ):
        sandbox.return_value.__enter__.return_value = box
        result = trial(1, "before", load_config(), client)
    box.evaluate.assert_called_once()
    assert result["requests"] == MAX_REQUESTS
    assert client.call_count == MAX_REQUESTS
    assert len(result["events"]) == MAX_REQUESTS
    assert [step["requests"] for step in result["stages"]] == [4, 5, 4, 3]
    assert result["passed"]

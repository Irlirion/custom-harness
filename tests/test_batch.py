import json
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from benchmarks.evidence.batch import MAX_REQUESTS, apply, model_source, trial
from harness.runtime import load_config


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("def f(): pass", "def f(): pass"),
        ("```python\ndef f(): pass\n```", "def f(): pass"),
        ("```python\ndef f(): pass", ""),
        ("\x00", ""),
    ],
    ids=["raw", "fenced", "truncated", "nul"],
)
def test_extracts_only_complete_source(answer, expected):
    assert model_source(answer) == expected


def test_candidate_check_and_application_share_isolated_entrypoint(tmp_path):
    root = tmp_path
    (root / "examples.json").write_text("{}")
    modules = {
        "demo": {"KEY": "setting", "LEGACY": "old_setting", "DEFAULT": "default"},
    }

    def execute(args, *, data, check):
        entrypoint = shlex.split(args[-2])
        return subprocess.run(
            [sys.executable, *entrypoint[1:]],
            cwd=root,
            input=data,
            capture_output=True,
            check=check,
        )

    box = SimpleNamespace(run=execute)
    invalid = "def example(KEY, LEGACY, DEFAULT):\n    return {LEGACY: DEFAULT}"
    assert apply(box, "example", invalid, modules) == "examples"
    assert (root / "examples.json").read_text() == "{}"
    valid = "def example(KEY, LEGACY, DEFAULT):\n    return dict([(KEY, DEFAULT)])"
    assert apply(box, "example", valid, modules) == "applied"
    assert json.loads((root / "examples.json").read_text()) == {"demo": {"setting": "default"}}


@pytest.mark.parametrize("variant", ["before", "after"])
def test_each_stage_retries_only_after_explicit_public_failure(variant):

    def answer(messages, tools, max_tokens):
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "private generated source"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 15, "private": "server text"},
        }

    client = Mock(side_effect=answer)
    modules = {f"m{n}": {"constants": {}} for n in range(12)}
    box = Mock(task="public original task")
    box.evaluate.return_value = {"modules": 12, "cases": 840}
    with (
        patch("benchmarks.evidence.batch.Sandbox") as sandbox,
        patch("benchmarks.evidence.batch.snapshot", return_value={"modules": modules}),
        patch(
            "benchmarks.evidence.batch.apply",
            side_effect=["resolver", "applied", "applied", "applied"],
        ),
        patch("sys.stdout"),
    ):
        sandbox.return_value.__enter__.return_value = box
        result = trial(1, variant, load_config(), client)
    assert result["passed"]
    assert result["requests"] == 4
    assert [stage["requests"] for stage in result["stages"]] == [2, 1, 1]
    assert result["stages"][0]["public"] == ["resolver", "applied"]
    prompts = [invocation.args[0][1]["content"] for invocation in client.call_args_list]
    assert sum("Public check feedback" in prompt for prompt in prompts) == 1
    assert all("public original task" in prompt for prompt in prompts)
    assert "private generated source" not in json.dumps(result)
    assert "server text" not in json.dumps(result)
    box.evaluate.assert_called_once()


def test_all_stage_budgets_fit_in_the_global_ceiling():
    from benchmarks.evidence.batch import SETTINGS

    assert sum(stage["requests"] for stage in SETTINGS["stages"]) == MAX_REQUESTS

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


class PipelineTests(unittest.TestCase):
    def test_snapshot_uses_real_fixture_and_exposes_only_public_observations(self):
        modules = read_config(DEFAULT_CONFIG.with_name("refactor.toml"))["modules"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture"
            create(path, modules)

            def execute(args):
                assert args[0] == "python"
                return subprocess.run(
                    [sys.executable, *args[1:]], cwd=path, capture_output=True, check=True
                )

            state = snapshot(SimpleNamespace(run=execute))
            original = (path / "TASK.md").read_text()
        self.assertEqual(list(state["modules"]), sorted(modules))
        self.assertEqual(list(state["samples"]), ["accounts.py"])
        self.assertFalse(state["shared"])
        feedback = diagnostics(state, state["modules"])
        self.assertEqual(len(feedback["resolver"]), 1)
        self.assertEqual(len(feedback["delegation"]), 12)
        prompt = task_prompt(original, STEPS["steps"][1], state, state["modules"], [])
        self.assertIn(original.strip(), prompt)
        self.assertIn("Observed accounts.py", prompt)
        self.assertNotIn("/verify.py", prompt)

    def test_baseline_accepts_multiple_calls_with_recoverable_bad_json(self):
        client = Mock(
            side_effect=[
                response("tool_calls", [tool_call("a", "{"), tool_call("b", '{"command":"ls"}')]),
                response(),
            ]
        )
        shell = Mock(return_value=("output", 0))
        events = []
        self.assertEqual(
            before("step", client, shell, load_config(), events.append), ("final", "done")
        )
        shell.assert_called_once_with("ls")
        messages, schemas, max_tokens = client.call_args.args
        self.assertEqual([m["tool_call_id"] for m in messages[-2:]], ["a", "b"])
        self.assertEqual([schema["function"]["name"] for schema in schemas], ["bash"])
        self.assertEqual(max_tokens, 1024)
        self.assertEqual(events[0]["calls"][0]["exit"], "bad_json")

    def test_truncated_commands_are_not_executed(self):
        client = Mock(return_value=response("length", [tool_call("a", '{"command":"ls"}')]))
        shell = Mock()
        self.assertEqual(before("step", client, shell, load_config(), lambda _: None)[0], "length")
        shell.assert_not_called()

    def test_budget_counts_summaries_and_turns_together(self):
        client = Mock(return_value=response())
        budget = Budget(client, Mock(), 30)
        budget.limit = 2
        budget.request([], [{"type": "function"}], 1024)
        budget.request([], [], 384)
        with self.assertRaisesRegex(APIError, "request_limit"):
            budget.request([], [], 384)
        self.assertEqual(client.call_count, 2)

    def test_after_uses_harness_schemas_in_fresh_stage_conversations(self):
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
        self.assertEqual(result["requests"], 4)
        self.assertTrue(result["passed"])
        for messages, tools, max_tokens in [
            invocation.args for invocation in client.call_args_list
        ]:
            self.assertEqual([msg["role"] for msg in messages], ["system", "user"])
            self.assertIn("unchanged public task", messages[1]["content"])
            self.assertEqual(
                [tool["function"]["name"] for tool in tools], ["bash", "search", "load", "invoke"]
            )
            self.assertEqual(max_tokens, 1024)

    def test_attempt_cannot_exceed_16_requests_and_evaluates_once_at_end(self):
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
        self.assertEqual(result["requests"], MAX_REQUESTS)
        self.assertEqual(client.call_count, MAX_REQUESTS)
        self.assertEqual(len(result["events"]), MAX_REQUESTS)
        self.assertEqual([step["requests"] for step in result["stages"]], [4, 5, 4, 3])
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()

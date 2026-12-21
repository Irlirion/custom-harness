import json
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmarks.evidence.batch import MAX_REQUESTS, apply, model_source, trial
from harness.runtime import load_config


class BatchTests(unittest.TestCase):
    def test_extracts_only_complete_source(self):
        for answer in ("def f(): pass", "```python\ndef f(): pass\n```"):
            self.assertEqual(model_source(answer), "def f(): pass")
        self.assertEqual(model_source("```python\ndef f(): pass"), "")
        self.assertEqual(model_source("\x00"), "")

    def test_candidate_check_and_application_share_isolated_entrypoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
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
            self.assertEqual(apply(box, "example", invalid, modules), "examples")
            self.assertEqual((root / "examples.json").read_text(), "{}")
            valid = "def example(KEY, LEGACY, DEFAULT):\n    return dict([(KEY, DEFAULT)])"
            self.assertEqual(apply(box, "example", valid, modules), "applied")
            self.assertEqual(
                json.loads((root / "examples.json").read_text()),
                {"demo": {"setting": "default"}},
            )

    def test_each_stage_retries_only_after_explicit_public_failure(self):
        for variant in ("before", "after"):
            with self.subTest(variant=variant):
                self._check_retry(variant)

    def _check_retry(self, variant):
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
        self.assertTrue(result["passed"])
        self.assertEqual(result["requests"], 4)
        self.assertEqual([stage["requests"] for stage in result["stages"]], [2, 1, 1])
        self.assertEqual(result["stages"][0]["public"], ["resolver", "applied"])
        prompts = [invocation.args[0][1]["content"] for invocation in client.call_args_list]
        self.assertEqual(sum("Public check feedback" in prompt for prompt in prompts), 1)
        self.assertTrue(all("public original task" in prompt for prompt in prompts))
        self.assertNotIn("private generated source", json.dumps(result))
        self.assertNotIn("server text", json.dumps(result))
        box.evaluate.assert_called_once()

    def test_all_stage_budgets_fit_in_the_global_ceiling(self):
        from benchmarks.evidence.batch import SETTINGS

        self.assertEqual(sum(stage["requests"] for stage in SETTINGS["stages"]), MAX_REQUESTS)


if __name__ == "__main__":
    unittest.main()

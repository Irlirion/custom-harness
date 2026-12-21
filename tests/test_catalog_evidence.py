import json
import unittest

from benchmarks.evidence.catalog import Observer, fixture
from harness.runtime import load_config, run


class CatalogEvidenceTests(unittest.TestCase):
    def test_runtime_evidence_requires_the_loaded_tool(self):
        for case in fixture(25117):
            for terminal_tool in ("invoke", "bash"):
                with self.subTest(case=case.name, terminal_tool=terminal_tool):
                    self.check_trial(case, terminal_tool)

    def check_trial(self, case, terminal_tool):
        steps = iter(
            [
                ("search", {"query": case.skill}),
                ("load", {"id": case.skill}),
                ("search", {"query": case.tool}),
                ("load", {"id": case.tool}),
                (
                    terminal_tool,
                    {"id": case.tool, "value": case.filename}
                    if terminal_tool == "invoke"
                    else {"command": f"cat {case.filename}"},
                ),
            ]
        )

        def model(messages, tools, max_tokens):
            step = next(steps, None)
            message = {"role": "assistant", "content": case.expected}
            finish = "stop"
            if step:
                name, args = step
                message["tool_calls"] = [
                    {
                        "id": f"call-{len(messages)}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ]
                message["content"] = None
                finish = "tool_calls"
            return {
                "choices": [{"message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

        def shell(command):
            self.assertIn(case.filename, command)
            return f"Exit code: 0\n{case.content[-512:]}", 0

        observer = Observer(model, case)
        events = []
        status, answer = run("Run the task", observer, shell, load_config(), events.append)
        self.assertEqual((status, answer), ("final", case.expected))
        self.assertTrue(observer.skill_loaded)
        self.assertTrue(observer.tool_loaded)
        self.assertEqual(observer.invoked, terminal_tool == "invoke")
        self.assertTrue(all(event["usage"]["prompt_tokens"] == 100 for event in events))
        self.assertNotIn(case.expected, json.dumps([observer.actions, events]))

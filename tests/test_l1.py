import json
import unittest

from benchmarks.client import DEFAULT_CONFIG, read_config, validate
from benchmarks.l1.audit import evaluate
from benchmarks.l1.dataset import generate


class L1Tests(unittest.TestCase):
    def setUp(self):
        self.settings = read_config(DEFAULT_CONFIG)["l1"]
        self.fixture = read_config(DEFAULT_CONFIG.parent / self.settings["fixture"])
        self.tasks = list(generate(42, self.fixture, self.settings))
        self.task = next(t for t in self.tasks if t.case == "lookup")
        self.registry = self.task.registry(self.fixture, self.settings)

    def test_ranking_and_missing(self):
        task = self.task
        self.assertEqual(len(task.entries), 30)
        self.assertEqual(self.registry.search(task.alias)["matches"], [])
        hits = self.registry.search(f"{task.target.domain} {task.target.field}")["matches"]
        self.assertEqual(hits[0]["id"], task.target.id)
        self.assertGreater(len(hits), 1)
        self.assertNotIn("parameters", hits[0])

    def test_permissions(self):
        args = json.dumps({"id": self.task.target.id, "args": {"name": self.task.record}})
        self.assertEqual(self.registry.execute("invoke", args)["error"], "load_required")
        self.assertIn("error", self.registry.execute("load", '{"id":"unknown"}'))
        self.assertIn("error", self.registry.execute("invoke", "{"))

    def test_replay(self):
        target = self.task.target
        query = f"{target.domain} {target.field}"
        steps = []
        calls = [
            ("search", {"query": query}),
            ("load", {"id": target.id}),
            ("invoke", {"id": target.id, "args": {"name": self.task.record}}),
        ]
        for name, args in calls:
            fn = {"name": name, "arguments": json.dumps(args)}
            call = {"type": "function", "id": name, "function": fn}
            steps.append(
                {
                    "role": "assistant",
                    "finish": "tool_calls",
                    "tool_calls": [call],
                    "reply_id": name,
                    "reply": self.registry.execute(name, fn["arguments"]),
                }
            )
        steps.append({"role": "assistant", "finish": "stop", "content": target.value})
        self.assertEqual(evaluate(self.task, steps, self.fixture, self.settings), (True, True))
        self.assertEqual(
            evaluate(self.task, steps[-1:], self.fixture, self.settings), (False, True)
        )
        steps[-2]["reply"]["value"] = "forged"
        with self.assertRaises(ValueError):
            evaluate(self.task, steps, self.fixture, self.settings)

    def test_invalid_protocol(self):
        call = {"type": "function", "id": "x", "function": {"name": "search", "arguments": "{}"}}
        msg = {"role": "assistant", "tool_calls": [call]}
        for message, reason in [
            (msg, "stop"),
            (msg, "tool_calls"),
            (dict(msg, role="tool"), "stop"),
            (dict(msg, tool_calls=False, content="x"), "stop"),
        ]:
            with self.assertRaises(ValueError):
                validate(message, reason, {"x"})

    def test_isolation_and_schema(self):
        target = self.task.target
        self.registry.execute("load", json.dumps({"id": target.id}))
        invalid = json.dumps({"id": target.id, "args": {"name": self.task.record, "extra": True}})
        self.assertEqual(self.registry.execute("invoke", invalid)["error"], "invalid_args")
        other = self.task.registry(self.fixture, self.settings)
        self.assertEqual(other.execute("invoke", invalid)["error"], "load_required")

    def test_holdout_and_uniqueness(self):
        targets = [task.target for task in self.tasks if task.target]
        pairs = {(target.domain, target.field) for target in targets}
        self.assertEqual(len(pairs), len(targets))
        for task in self.tasks:
            if task.target:
                self.assertIn(task.target.domain, self.fixture["holdout_domains"])
                self.assertNotIn(task.target.value, task.prompt)
                self.assertNotIn(task.target.id, task.prompt)

    def test_report_rejects_partial_run(self):
        from benchmarks.l1.audit import report

        header = {"settings": self.settings, "fixture": self.fixture, "seed": 42}
        with self.assertRaises(ValueError):
            report([header])

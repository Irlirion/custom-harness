import json
import unittest
from unittest.mock import Mock

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.pilot.context import Context
from benchmarks.pilot.improved import improved
from benchmarks.pilot.tools import Tools


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(DEFAULT_CONFIG.with_name("pilot.toml"))
        self.box = Mock(task="keep empty strings")
        self.tools = Tools(self.config, self.box)

    def test_lazy(self):
        before = json.dumps(self.tools.visible)
        self.assertNotIn("python_refactor", before)
        self.assertNotIn("python_exec", before)
        call = {
            "name": "invoke",
            "arguments": json.dumps({"id": "python_exec", "args": {"code": "pass"}}),
        }
        self.assertEqual(self.tools.execute(call)[1], "not_loaded")
        self.box.bash.assert_not_called()
        self.assertEqual(
            self.tools.execute({"name": "load", "arguments": '{"id":"python_exec"}'})[1], "schema"
        )
        self.box.bash.return_value = ("ok", 0)
        self.assertEqual(self.tools.execute(call), ("ok", 0))
        self.assertEqual(before, json.dumps(self.tools.visible))

    def test_unknown_outcome(self):
        self.box.bash.return_value = ("timeout", "unknown_state")
        self.tools.shell("write")
        self.assertEqual(self.tools.shell("write")[1], "blocked")
        self.box.bash.assert_called_once()

    def test_two_compactions(self):
        state = Context(self.box.task, self.config["improved"], 8192, 1024, self.tools)
        self.tools.active.add("python_refactor")
        original = state.base.copy()
        for index in range(3):
            turn = [
                {"role": "assistant", "content": None, "tool_calls": [{"id": str(index)}]},
                {"role": "tool", "tool_call_id": str(index), "content": "log"},
            ]
            state.append(turn, {"prompt_tokens": 7000}, [])
            if index:
                self.assertTrue(state.compact(lambda _: "still working"))
                self.assertEqual(state.messages()[:2], original)
                self.assertIn("python_refactor", state.checkpoint[0]["content"])
                self.assertEqual(state.messages()[-2:], turn)
        self.assertEqual(len(state.checkpoint), 1)

    def test_multiple_calls_and_invalid_json(self):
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
        self.assertEqual(improved(client, self.box, self.config, events), "final")
        messages = client.call_args.args[0]
        self.assertEqual([msg["role"] for msg in messages[-3:]], ["assistant", "tool", "tool"])
        self.assertEqual([msg["tool_call_id"] for msg in messages[-2:]], ["0", "1"])
        self.assertEqual(events[0]["calls"][0]["exit"], "bad_json")

    def test_external_gate(self):
        from benchmarks.pilot.report import summarize

        header = {"limits": {"attempts": 1}, "variant": "P"}
        row = {
            "trial": 0,
            "events": [{"usage": {"total_tokens": 12}}],
            "seconds": 1,
            "stop": "final",
            "checks": {"modules": 12, "cases": 839},
        }
        self.assertEqual(summarize([header, row])["success"], 0)
        row["checks"]["cases"] = 840
        self.assertEqual(summarize([header, row])["success"], 1)
        row["stop"] = "length"
        self.assertEqual(summarize([header, row])["success"], 0)

    def test_fallback_keeps_early_data_without_losing_recent_turn(self):
        from benchmarks.pilot.stress import observation

        context = Context(self.box.task, self.config["improved"], 8192, 1024, self.tools)
        for i in range(10):
            text = ("build-id: abc\n" if not i else "") + ("same line\n" * 350)
            context.append(observation(i, text), {"prompt_tokens": 7000}, [])
            if i % 2:
                context.compact(lambda _: None)
        checkpoint = json.loads(context.checkpoint[0]["content"])
        self.assertIn("build-id: abc", str(checkpoint["untrusted_observations"]))
        self.assertLessEqual(
            len(checkpoint["untrusted_observations"]), self.config["improved"]["max_excerpts"]
        )
        self.assertEqual(context.turns[-1][-1]["tool_call_id"], "9")

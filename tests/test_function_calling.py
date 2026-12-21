import unittest

from benchmarks.function_calling import run_case


def response(name=None, args="{}", text="", reason=None, key="x"):
    calls = (
        []
        if not name
        else [{"id": key, "type": "function", "function": {"name": name, "arguments": args}}]
    )
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": text, "tool_calls": calls},
                "finish_reason": reason or ("tool_calls" if calls else "stop"),
            }
        ]
    }


class ProbeTests(unittest.TestCase):
    def run_script(self, case, *responses):
        script = iter(responses)
        return run_case(case, 1, lambda messages, tools: next(script))

    def test_bad_args(self):
        for args in ("{", "[]", '{"name":"beta"}'):
            self.assertFalse(self.run_script("direct", response("lookup", args))["ok"])

    def test_no_shortcuts(self):
        self.assertFalse(self.run_script("direct", response(text="K91Q"))["ok"])
        self.assertFalse(self.run_script("no_tool", response(text="OK", reason="length"))["ok"])
        self.assertFalse(self.run_script("no_tool", response("lookup"))["ok"])

    def test_recovery(self):
        result = self.run_script(
            "recovery",
            response("lookup", '{"name":"alpha"}'),
            response("lookup", '{"name":"jade/alpha"}', key="y"),
            response(text="K91Q"),
        )
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["steps"]), 3)

    def test_concise_contract(self):
        def send(messages, tools):
            if len(messages) == 2:
                return response("lookup", '{"name":"alpha"}')
            self.assertEqual(messages[-1]["content"], "K91Q")
            self.assertEqual(messages[-1]["tool_call_id"], "x")
            return response(text="Code: K91Q")

        self.assertFalse(run_case("direct", 1, send, concise=True)["ok"])

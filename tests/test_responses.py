import unittest

from benchmarks.responses import probe


class ResponseTests(unittest.TestCase):
    def answer(self, item):
        return {
            "output": [item],
            "usage": {"input_tokens": 100, "output_tokens": 5},
            "status": "completed",
        }

    def test_round_trip(self):
        def send(history):
            if len(history) == 1:
                return self.answer(
                    {
                        "type": "function_call",
                        "call_id": "c",
                        "name": "lookup",
                        "arguments": '{"name":"demo"}',
                    }
                )
            self.assertEqual(
                history[-1], {"type": "function_call_output", "call_id": "c", "output": "v"}
            )
            return self.answer(
                {"type": "message", "content": [{"type": "output_text", "text": "v"}]}
            )

        result = probe(send, "test", "demo", "v")
        self.assertTrue(result["final"])
        self.assertIsNone(result["steps"][1]["cached"])

    def test_invalid_args(self):
        result = probe(
            lambda _: self.answer(
                {"type": "function_call", "call_id": "c", "name": "lookup", "arguments": "{"}
            ),
            "test",
            "demo",
            "v",
        )
        self.assertFalse(result["call"])
        self.assertFalse(result["final"])

import json
import unittest

from benchmarks.evidence.incident import fixture
from benchmarks.evidence.replay import trial
from harness.runtime import load_config


class ReplayTests(unittest.TestCase):
    def test_paired_replay_only_bills_remote_requests_and_preserves_markers(self):
        seed = 25117
        files, _, first, last = fixture(seed)
        config = load_config()
        requests = []

        def client(messages, tools, max_tokens):
            requests.append((messages, tools, max_tokens))
            content = f"{first} {last}" if tools else "Checked report links."
            return {
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
                ],
                "usage": {"prompt_tokens": 271, "completion_tokens": 10},
            }

        before = trial(seed, "before", config, client)
        after = trial(seed, "after", config, client)
        self.assertEqual(len([request for request in requests if request[1]]), 2)
        self.assertEqual(len(requests), len(before["events"]) + len(after["events"]))
        self.assertEqual(requests[0][1], requests[-1][1])
        self.assertEqual(requests[0][0][:2], requests[-1][0][:2])
        for series in (before, after):
            self.assertTrue(series["exact"])
            self.assertTrue(series["ordered"])
            self.assertTrue(series["first_in_prompt"])
            self.assertTrue(series["last_in_prompt"])
            self.assertEqual(series["reads"], list(files))
            self.assertEqual(
                series["received_bytes"], sum(len(text.encode()) for text in files.values())
            )
            self.assertNotIn(first, json.dumps(series))
        self.assertEqual(before["final_control_prefix"], before["control_messages"])
        self.assertGreaterEqual(after["final_control_prefix"], 2)
        self.assertGreaterEqual(after["compactions"], 1)
        self.assertEqual(len(after["unchanged_prefixes"]), len(files) + 3)

    def test_terminal_tool_call_is_recorded_but_never_dispatched(self):
        def client(messages, tools, max_tokens):
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {"function": {"name": "bash", "arguments": '{"command":"extra"}'}}
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 21},
            }

        result = trial(25117, "after", load_config(), client)
        self.assertEqual(result["stop"], "invalid_response")
        self.assertEqual(result["events"][-1]["usage"]["prompt_tokens"], 21)
        self.assertEqual(result["events"][-1]["calls"], [])

    def test_low_cardinality_columns_avoid_model_summary(self):
        requests = []

        def client(messages, tools, max_tokens):
            requests.append(bool(tools))
            return {
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "notes"}}
                ]
            }

        row = trial(25117, "after", load_config(), client, varied=True)
        self.assertEqual(requests, [True])
        self.assertEqual(len(row["events"]), len(requests))
        self.assertTrue(row["first_in_prompt"])
        self.assertTrue(row["last_in_prompt"])

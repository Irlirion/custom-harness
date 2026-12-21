import json

from benchmarks.evidence.incident import fixture
from benchmarks.evidence.replay import trial
from harness.runtime import load_config


def test_paired_replay_only_bills_remote_requests_and_preserves_markers():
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
    assert len([request for request in requests if request[1]]) == 2
    assert len(requests) == len(before["events"]) + len(after["events"])
    assert requests[0][1] == requests[-1][1]
    assert requests[0][0][:2] == requests[-1][0][:2]
    for series in (before, after):
        assert series["exact"]
        assert series["ordered"]
        assert series["first_in_prompt"]
        assert series["last_in_prompt"]
        assert series["reads"] == list(files)
        assert series["received_bytes"] == sum(len(text.encode()) for text in files.values())
        assert first not in json.dumps(series)
    assert before["final_control_prefix"] == before["control_messages"]
    assert after["final_control_prefix"] >= 2
    assert after["compactions"] >= 1
    assert len(after["unchanged_prefixes"]) == len(files) + 3


def test_terminal_tool_call_is_recorded_but_never_dispatched():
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
    assert result["stop"] == "invalid_response"
    assert result["events"][-1]["usage"]["prompt_tokens"] == 21
    assert result["events"][-1]["calls"] == []


def test_low_cardinality_columns_avoid_model_summary():
    requests = []

    def client(messages, tools, max_tokens):
        requests.append(bool(tools))
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": "notes"}}
            ]
        }

    row = trial(25117, "after", load_config(), client, varied=True)
    assert requests == [True]
    assert len(row["events"]) == len(requests)
    assert row["first_in_prompt"]
    assert row["last_in_prompt"]

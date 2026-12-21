import json

import pytest

from benchmarks.evidence.catalog import Observer, fixture
from harness.runtime import load_config, run


@pytest.mark.parametrize("case", fixture(25117), ids=lambda case: case.name)
@pytest.mark.parametrize("terminal_tool", ["invoke", "bash"])
def test_runtime_evidence_requires_the_loaded_tool(case, terminal_tool):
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
        assert case.filename in command
        return f"Exit code: 0\n{case.content[-512:]}", 0

    observer = Observer(model, case)
    events = []
    status, answer = run("Run the task", observer, shell, load_config(), events.append)
    assert (status, answer) == ("final", case.expected)
    assert observer.skill_loaded
    assert observer.tool_loaded
    assert observer.invoked == (terminal_tool == "invoke")
    assert all(event["usage"]["prompt_tokens"] == 100 for event in events)
    assert case.expected not in json.dumps([observer.actions, events])

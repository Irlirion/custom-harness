from dataclasses import dataclass, field

import pytest

from harness.context import Context


@dataclass
class Tools:
    visible: list = field(default_factory=list)
    active: set[str] = field(default_factory=set)


def tool_turn(label, output):
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": label,
                    "type": "function",
                    "function": {"name": "read_log", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": label, "content": output},
    ]


def noise(label, fact):
    rows = [f"{label} heartbeat {index} processed" for index in range(145)]
    rows.insert(37, fact)
    return "\n".join(rows)


def make_context(**config):
    return Context(
        "Preserve exact data.",
        "Finish the diagnostic task.",
        Tools(visible=[{"name": "read_log"}]),
        {"context_length": 1500, "max_tokens": 150, **config},
    )


def test_requests_keep_existing_prefix_until_compaction():
    context = make_context()
    base = context.messages()
    first = tool_turn("first", "before")
    context.append(first, {}, [])
    request = context.messages()
    context.tools.active.add("lookup")
    context.append(tool_turn("second", "after"), {}, [])
    assert context.messages()[: len(request)] == request
    assert context.messages()[:2] == base
    assert not context.compact(lambda _: pytest.fail("unexpected summary request"))


def test_two_compactions_preserve_early_distinct_line_without_summary():
    context = make_context()
    base = context.messages()
    early = "Reference checksum: AX5QDP"
    later = "Error: parser failed at records.csv"
    context.tools.active.add("log-reader")

    def unavailable(_):
        raise OSError("summary offline")

    context.append(tool_turn("early", noise("batch", early)), {}, [{"exit": 0}])
    assert context.compact(unavailable)
    assert early in context.messages()[3]["content"]
    assert context.last_compaction["summary"] == "extractive"

    context.append(tool_turn("later", later + "\n" + "data " * 900), {}, [{"exit": 1}])
    newest = tool_turn("newest", "Queued verification")
    context.append(newest, {}, [{"exit": "queued"}])
    assert context.compact(lambda _: None)
    assert context.messages()[:2] == base
    memory = context.messages()[3]["content"]
    assert memory.count(early) == 1
    assert later in memory
    assert "log-reader" in memory
    assert '{"exit":1}' in memory
    assert context.messages()[-2] == newest[0]
    assert context.messages()[-1]["tool_call_id"] == newest[1]["tool_call_id"]
    assert context.messages()[-1]["content"].endswith(newest[1]["content"])
    prefix = context.messages()
    context.append(tool_turn("extra", "after checkpoint"), {}, [])
    assert context.messages()[: len(prefix)] == prefix
    assert newest[1]["content"] == "Queued verification"
    assert context.compaction_point == 2
    assert context.estimate() <= context.budget


def test_summary_receives_closed_tool_turn_and_preserves_prior_summary_on_failure():
    context = make_context()
    first = tool_turn("first", "Imported the samples." + " data" * 100)
    context.append(first, {}, [])

    requests = []

    def summarize(messages):
        requests.append(messages)
        return "Next: verify one empty import."

    assert context.compact(summarize, force=True)
    assert requests[0][2:4] == first
    assert requests[0][-1]["role"] == "user"
    context.append(tool_turn("second", noise("batch", "Batch number 84739")), {}, [])
    assert context.compact(lambda _: None)
    assert "Next: verify one empty import." in context.messages()[3]["content"]


def test_unsatisfiable_prefix_fails_without_summarizing():
    context = Context(
        "System",
        "large task " * 1000,
        Tools(),
        {"context_length": 500, "max_tokens": 150},
    )
    with pytest.raises(OverflowError, match="context_budget_exceeded"):
        context.compact(lambda _: pytest.fail("unexpected summary request"))


def test_server_overflow_can_force_a_reduction_below_threshold():
    context = make_context()
    context.append(tool_turn("failed", "error: unexpected token" + " data" * 100), {}, [])
    before = context.estimate()
    assert context.compact(lambda _: None, force=True)
    assert context.estimate() < before
    assert context.last_compaction["forced"]


def test_log_projection_removes_stale_fields_and_freezes_the_prefix():
    context = make_context(context_length=5500)
    for i in range(3):
        context.append(tool_turn(str(i), noise("batch", f"Target: {i}.txt\nRef: abc")), {}, [])
    assert context.compact(lambda _: None)
    prefix = context.messages()
    text = str(prefix)
    assert "Ref: abc" in text
    assert "Target: 2.txt" in text
    assert "Target: 0.txt" not in text
    context.append(tool_turn("new", noise("batch", "Error in file")), {}, [])
    assert context.messages()[: len(prefix)] == prefix
    assert "Error in file" in context.messages()[-1]["content"]
    assert len(context.messages()[-1]["content"]) < 300


def test_many_distinct_columns_still_request_a_summary():
    context = make_context()
    source = "\n".join(
        f"report {chr(1000 + i)} {chr(1300 + i)} {chr(1500 + i)}" for i in range(260)
    )
    context.append(tool_turn("data", source), {}, [])
    assert context.compact(lambda _: "Distinct observations.")
    assert context.last_compaction["summary"] == "model"


def test_consumed_file_reference_does_not_prompt_another_read():
    context = make_context()
    context.append(tool_turn("a", noise("batch", "Source: next.txt\nRef: hello")), {}, [])
    current = tool_turn("b", "Finished")
    current[0]["tool_calls"][0]["function"]["arguments"] = '{"path":"next.txt"}'
    context.append(current, {}, [])
    assert context.compact(lambda _: None)
    assert "Source: next.txt" not in context.messages()[-1]["content"]
    assert "Ref: hello" in context.messages()[-1]["content"]

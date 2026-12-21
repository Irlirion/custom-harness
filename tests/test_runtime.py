import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from harness.__main__ import LocalShell, main
from harness.client import APIError, Client
from harness.runtime import load_config, run


def call(key, name="bash", arguments='{"command":"echo ok"}'):
    return {"id": key, "type": "function", "function": {"name": name, "arguments": arguments}}


def response(finish="stop", content="done", calls=None, usage=None):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def events():
    return []


@pytest.fixture
def shell():
    return Mock(return_value=("ok", 0))


def test_successful_extension_separates_data_from_output_reminder(config, events, shell):
    client = Mock(
        side_effect=[
            response("tool_calls", None, [call("load", "load", '{"id":"read_text"}')]),
            response(
                "tool_calls",
                None,
                [call("read", "invoke", '{"id":"read_text","value":"hello"}')],
            ),
            response(content="unchanged answer"),
        ]
    )
    assert run("task", client, shell, config, events.append) == ("final", "unchanged answer")
    assert client.call_args.args[0][-1]["content"].startswith("ok\n[End of tool output]")


def test_multiple_calls_and_invalid_json(config, events, shell):
    client = Mock(
        side_effect=[
            response("tool_calls", None, [call("a", arguments="{"), call("b")]),
            response(),
        ]
    )
    assert run("task", client, shell, config, events.append) == ("final", "done")
    shell.assert_called_once_with("echo ok")
    messages = client.call_args.args[0]
    assert [msg["role"] for msg in messages[-3:]] == ["assistant", "tool", "tool"]
    assert [msg["tool_call_id"] for msg in messages[-2:]] == ["a", "b"]
    assert events[0]["calls"][0]["exit"] == "bad_json"


@pytest.mark.parametrize(
    ("finish", "ids", "expected"),
    [
        ("length", ["a"], "length"),
        ("tool_calls", ["a", "a"], "invalid_ids"),
        ("stop", ["a"], "invalid_tool_call"),
    ],
)
def test_truncated_or_duplicate_calls_are_never_run(config, events, shell, finish, ids, expected):
    client = Mock(return_value=response(finish, None, [call(key) for key in ids]))
    status, _ = run("task", client, shell, config, events.append)
    assert status == expected
    shell.assert_not_called()


def test_unknown_state_stops_before_next_call(config, events, shell):
    shell.return_value = ("may have executed", "unknown_state")
    client = Mock(return_value=response("tool_calls", None, [call("a"), call("b")]))
    assert run("task", client, shell, config, events.append) == ("unknown_state", "")
    shell.assert_called_once()
    client.assert_called_once()
    assert events[0]["calls"] == [{"name": "bash", "exit": "unknown_state"}]


def test_overflow_after_tool_forces_summary_and_retries_once(config, events, shell):
    shell.return_value = ("line of output\n" * 60, 0)
    client = Mock(
        side_effect=[
            response("tool_calls", None, [call("a")]),
            APIError("context_budget_exceeded"),
            response(content="summary", usage={"total_tokens": 88}),
            response(),
        ]
    )
    assert run("task", client, shell, config, events.append) == ("final", "done")
    assert [event["kind"] for event in events] == ["turn", "turn", "summary", "turn"]
    assert events[2]["usage"] == {"total_tokens": 88}
    assert client.call_args_list[2].args[1:] == ([], 384)
    assert events[3]["compacted"]
    assert events[3]["compaction"]["forced"]


def test_usage_metrics_exclude_server_supplied_text(config, events, shell):
    usage = {
        "prompt_tokens": 21,
        "sensitive": "hidden",
        "prompt_tokens_details": {"cached_tokens": 12, "sensitive": "hidden"},
    }
    client = Mock(
        side_effect=[
            response("tool_calls", None, [call("a", "hidden")], usage),
            response(content="hidden"),
        ]
    )
    run("hidden", client, shell, config, events.append)
    assert "hidden" not in json.dumps(events)
    assert events[0]["usage"] == {
        "prompt_tokens": 21,
        "prompt_tokens_details": {"cached_tokens": 12},
    }


def test_summary_request_uses_same_reasoning_setting_and_omits_tools():
    client = Client(load_config()["client"], "key")
    with patch.object(client.opener, "open") as opener:
        opener.return_value.__enter__.return_value.read.return_value = b"{}"
        client([{"role": "user", "content": "summarize"}], [], 384)
    request = opener.call_args.args[0]
    assert request.full_url == "http://127.0.0.1:1234/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer key"
    payload = json.loads(request.data)
    assert payload["reasoning_effort"] == "none"
    assert payload["max_tokens"] == 384
    assert "tools" not in payload


def test_declined_command_does_not_start_subprocess():
    shell = LocalShell(Path.cwd(), 1, 120)
    with patch("builtins.input", return_value="no"), patch("subprocess.Popen") as popen:
        assert shell("echo no")[1] == "declined"
    popen.assert_not_called()


def test_commands_use_given_directory_and_receive_no_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_API_KEY", "secret")
    shell = LocalShell(tmp_path, 2, 1024, assume_yes=True)
    out, code = shell('printf "%s|%s" "$PWD" "${HARNESS_API_KEY-unset}"')
    assert code == 0
    assert out.partition("|")[2] == "unset"
    assert Path(out.partition("|")[0]).resolve() == tmp_path.resolve()


def test_output_is_bounded_and_timeout_marks_unknown_state():
    shell = LocalShell(Path.cwd(), 0.25, 4, assume_yes=True)
    assert shell("printf 123456") == ("1234\n[Output truncated.]", 0)
    assert shell("sleep 2")[1] == "unknown_state"


def test_cli_wires_overrides_and_console_result(capsys, monkeypatch):
    monkeypatch.delenv("HARNESS_CONTEXT_LENGTH", raising=False)
    with patch("harness.__main__.run", return_value=("final", "answer")) as runtime:
        assert main(["--model", "custom", "--yes", "question"]) == 0
    assert capsys.readouterr().out == "answer\n"
    task, client, shell, config = runtime.call_args.args
    assert task == "question"
    assert client.parameters["model"] == "custom"
    assert shell("printf ok") == ("Exit code: 0\nok", 0)
    assert config["context"]["context_length"] == 8192

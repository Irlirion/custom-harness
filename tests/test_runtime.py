import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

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


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.events = []
        self.shell = Mock(return_value=("ok", 0))

    def test_successful_extension_separates_data_from_output_reminder(self):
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
        self.assertEqual(
            run("task", client, self.shell, self.config, self.events.append),
            ("final", "unchanged answer"),
        )
        self.assertTrue(
            client.call_args.args[0][-1]["content"].startswith("ok\n[End of tool output]")
        )

    def test_multiple_calls_and_invalid_json(self):
        client = Mock(
            side_effect=[
                response("tool_calls", None, [call("a", arguments="{"), call("b")]),
                response(),
            ]
        )
        self.assertEqual(
            run("task", client, self.shell, self.config, self.events.append), ("final", "done")
        )
        self.shell.assert_called_once_with("echo ok")
        messages = client.call_args.args[0]
        self.assertEqual([msg["role"] for msg in messages[-3:]], ["assistant", "tool", "tool"])
        self.assertEqual([msg["tool_call_id"] for msg in messages[-2:]], ["a", "b"])
        self.assertEqual(self.events[0]["calls"][0]["exit"], "bad_json")

    def test_truncated_or_duplicate_calls_are_never_run(self):
        for finish, ids, expected in (
            ("length", ["a"], "length"),
            ("tool_calls", ["a", "a"], "invalid_ids"),
            ("stop", ["a"], "invalid_tool_call"),
        ):
            with self.subTest(finish=finish, ids=ids):
                client = Mock(return_value=response(finish, None, [call(key) for key in ids]))
                status, _ = run("task", client, self.shell, self.config, self.events.append)
                self.assertEqual(status, expected)
                self.shell.assert_not_called()

    def test_unknown_state_stops_before_next_call(self):
        self.shell.return_value = ("may have executed", "unknown_state")
        client = Mock(return_value=response("tool_calls", None, [call("a"), call("b")]))
        self.assertEqual(
            run("task", client, self.shell, self.config, self.events.append),
            ("unknown_state", ""),
        )
        self.shell.assert_called_once()
        client.assert_called_once()
        self.assertEqual(self.events[0]["calls"], [{"name": "bash", "exit": "unknown_state"}])

    def test_overflow_after_tool_forces_summary_and_retries_once(self):
        self.shell.return_value = ("line of output\n" * 60, 0)
        client = Mock(
            side_effect=[
                response("tool_calls", None, [call("a")]),
                APIError("context_budget_exceeded"),
                response(content="summary", usage={"total_tokens": 88}),
                response(),
            ]
        )
        self.assertEqual(
            run("task", client, self.shell, self.config, self.events.append), ("final", "done")
        )
        self.assertEqual(
            [event["kind"] for event in self.events], ["turn", "turn", "summary", "turn"]
        )
        self.assertEqual(self.events[2]["usage"], {"total_tokens": 88})
        self.assertEqual(client.call_args_list[2].args[1:], ([], 384))
        self.assertTrue(self.events[3]["compacted"])
        self.assertTrue(self.events[3]["compaction"]["forced"])

    def test_usage_metrics_exclude_server_supplied_text(self):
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
        run("hidden", client, self.shell, self.config, self.events.append)
        self.assertNotIn("hidden", json.dumps(self.events))
        self.assertEqual(
            self.events[0]["usage"],
            {"prompt_tokens": 21, "prompt_tokens_details": {"cached_tokens": 12}},
        )


class ClientTests(unittest.TestCase):
    def test_summary_request_uses_same_reasoning_setting_and_omits_tools(self):
        client = Client(load_config()["client"], "key")
        with patch.object(client.opener, "open") as opener:
            opener.return_value.__enter__.return_value.read.return_value = b"{}"
            client([{"role": "user", "content": "summarize"}], [], 384)
        request = opener.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:1234/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer key")
        payload = json.loads(request.data)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(payload["max_tokens"], 384)
        self.assertNotIn("tools", payload)


class LocalShellTests(unittest.TestCase):
    def test_declined_command_does_not_start_subprocess(self):
        shell = LocalShell(Path.cwd(), 1, 120)
        with patch("builtins.input", return_value="no"), patch("subprocess.Popen") as popen:
            self.assertEqual(shell("echo no")[1], "declined")
        popen.assert_not_called()

    def test_commands_use_given_directory_and_receive_no_api_key(self):
        with TemporaryDirectory() as path, patch.dict(os.environ, {"HARNESS_API_KEY": "secret"}):
            shell = LocalShell(Path(path), 2, 1024, assume_yes=True)
            out, code = shell('printf "%s|%s" "$PWD" "${HARNESS_API_KEY-unset}"')
        self.assertEqual(code, 0)
        self.assertEqual(out.partition("|")[2], "unset")
        self.assertEqual(Path(out.partition("|")[0]).resolve(), Path(path).resolve())

    def test_output_is_bounded_and_timeout_marks_unknown_state(self):
        shell = LocalShell(Path.cwd(), 0.25, 4, assume_yes=True)
        self.assertEqual(shell("printf 123456"), ("1234\n[Output truncated.]", 0))
        self.assertEqual(shell("sleep 2")[1], "unknown_state")

    def test_cli_wires_overrides_and_console_result(self):
        with (
            patch("harness.__main__.run", return_value=("final", "answer")) as runtime,
            patch("sys.stdout"),
        ):
            self.assertEqual(main(["--model", "custom", "--yes", "question"]), 0)
        task, client, shell, config = runtime.call_args.args
        self.assertEqual(task, "question")
        self.assertEqual(client.parameters["model"], "custom")
        self.assertEqual(shell("printf ok"), ("Exit code: 0\nok", 0))
        self.assertEqual(config["context"]["context_length"], 8192)


if __name__ == "__main__":
    unittest.main()

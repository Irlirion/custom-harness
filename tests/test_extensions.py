import json
import shlex
import unittest

from benchmarks.evidence.catalog import eager_schemas
from harness.tools import Tools


class ExtensionsTests(unittest.TestCase):
    def setUp(self):
        self.commands = []
        self.status = 0

        def shell(command):
            self.commands.append(command)
            return "shell output", self.status

        self.shell = shell
        self.tools = Tools(shell)

    def call(self, name, **args):
        return self.tools.execute({"name": name, "arguments": json.dumps(args)})

    def test_native_schemas_remain_constant_after_loading(self):
        original = json.dumps(self.tools.visible)
        self.assertEqual(
            [tool["function"]["name"] for tool in self.tools.visible],
            ["bash", "search", "load", "invoke"],
        )
        self.assertEqual(self.call("load", id="python_refactor")[1], "skill")
        self.assertEqual(self.call("load", id="python_exec")[1], "schema")
        self.assertEqual(self.tools.active, {"python_refactor", "python_exec"})
        self.assertEqual(json.dumps(self.tools.visible), original)

    def test_catalogue_searches_in_both_languages(self):
        text, status = self.call("search", query="анализ логов")
        hits = json.loads(text)
        self.assertEqual(status, "search")
        self.assertEqual(hits[0]["id"], "log_analysis")
        self.assertEqual(hits[0]["kind"], "skill")
        self.assertLessEqual(len(hits), 5)
        self.assertNotIn("instructions", hits[0])
        text, _ = self.call("search", query="read_text")
        self.assertEqual(json.loads(text)[0]["id"], "read_text")
        self.assertEqual(self.call("search", query="no-such-extension-xyz"), ("[]", "search"))

    def test_eager_projection_does_not_activate_tools(self):
        schemas = eager_schemas()
        self.assertEqual(len(schemas), 30)
        by_id = {schema["function"]["name"]: schema["function"] for schema in schemas}
        self.assertIn(
            self.tools.skill_instructions["log_analysis"], by_id["log_analysis"]["description"]
        )
        self.assertEqual(by_id["python_exec"]["parameters"]["required"], ["code"])
        self.assertEqual(self.tools.active, set())
        self.assertEqual(self.call("invoke", id="python_exec", value="print(1)")[1], "not_loaded")
        self.assertEqual(self.call("python_exec", code="print(1)")[1], "unsupported")

    def test_invoke_quotes_one_argument_and_uses_shell(self):
        value = "a file'; touch surprise; '.log"
        self.call("load", id="read_text")
        self.assertEqual(self.call("invoke", id="read_text", value=value), ("shell output", 0))
        self.assertEqual(shlex.split(self.commands[0]), ["head", "-c", "8192", "--", "./" + value])

    def test_nested_arguments_and_skills_get_specific_feedback(self):
        self.assertEqual(self.call("load", args={"id": "python_exec"})[1], "schema")
        value = "from pathlib import Path\nprint(Path('.').resolve())"
        self.assertEqual(self.call("invoke", args={"id": "python_exec", "code": value})[1], 0)
        self.assertEqual(shlex.split(self.commands[0]), ["python", "-B", "-c", value])
        self.assertEqual(self.call("invoke", id="log_analysis", value="build.log")[1], "skill_only")
        self.assertEqual(self.call("invoke", id="python_exec", value={"code": value})[1], "invalid")
        self.assertEqual(self.call("load", id="missing")[1], "unknown_id")
        self.assertEqual(self.tools.execute({"name": "invoke", "arguments": "{"})[1], "bad_json")
        self.assertEqual(len(self.commands), 1)

    def test_pathological_json_and_unusable_strings_are_recoverable(self):
        for arguments in ("[" * 1500 + "]" * 1500, '{"command":' + "9" * 5000 + "}"):
            with self.subTest(length=len(arguments)):
                result = self.tools.execute({"name": "bash", "arguments": arguments})
                self.assertIn(result[1], ("bad_json", "invalid"))
        for command in ("ls\x00", "ls\ud800"):
            self.assertEqual(self.call("bash", command=command)[1], "invalid")
        self.assertEqual(self.commands, [])

    def test_unknown_outcome_blocks_retry_across_entry_points(self):
        self.status = "unknown_state"
        self.call("load", id="python_exec")
        value = "print(1)"
        self.assertEqual(self.call("invoke", id="python_exec", value=value)[1], "unknown_state")
        self.assertEqual(self.call("bash", command=self.commands[0])[1], "blocked")
        self.assertEqual(len(self.commands), 1)
        self.status = 0
        self.assertEqual(self.call("bash", command="ls")[1], 0)

    def test_tail_respects_transport_limit_and_skill_recovery(self):
        self.tools = Tools(self.shell, output_bytes=150)
        self.call("load", id="tail_text")
        self.call("invoke", id="tail_text", value="task.log")
        self.assertEqual(shlex.split(self.commands[0]), ["tail", "-c", "150", "--", "./task.log"])
        self.call("load", id="log_analysis")
        reply, status = self.call("invoke", id="log_analysis")
        self.assertEqual(status, "skill_only")
        self.assertIn("tail_text", reply)
        self.assertIn("bash", reply)
        self.assertEqual(len(self.commands), 1)

    def test_contract_uses_no_example_project_path(self):
        reply, status = self.call("load", id="inspect_json")
        self.assertEqual(status, "schema")
        self.assertNotIn("config.json", reply)
        self.assertIn("value", reply)

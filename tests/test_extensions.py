import json
import shlex
from unittest.mock import Mock

import pytest

from benchmarks.evidence.catalog import eager_schemas
from harness.tools import Tools


@pytest.fixture
def shell():
    return Mock(return_value=("shell output", 0))


@pytest.fixture
def tools(shell):
    return Tools(shell)


def call(tools, name, **args):
    return tools.execute({"name": name, "arguments": json.dumps(args)})


def test_native_schemas_remain_constant_after_loading(tools):
    original = json.dumps(tools.visible)
    assert [tool["function"]["name"] for tool in tools.visible] == [
        "bash",
        "search",
        "load",
        "invoke",
    ]
    assert call(tools, "load", id="python_refactor")[1] == "skill"
    assert call(tools, "load", id="python_exec")[1] == "schema"
    assert tools.active == {"python_refactor", "python_exec"}
    assert json.dumps(tools.visible) == original


def test_catalogue_searches_in_both_languages(tools):
    text, status = call(tools, "search", query="анализ логов")
    hits = json.loads(text)
    assert status == "search"
    assert hits[0]["id"] == "log_analysis"
    assert hits[0]["kind"] == "skill"
    assert len(hits) <= 5
    assert "instructions" not in hits[0]
    text, _ = call(tools, "search", query="read_text")
    assert json.loads(text)[0]["id"] == "read_text"
    assert call(tools, "search", query="no-such-extension-xyz") == ("[]", "search")


def test_eager_projection_does_not_activate_tools(tools):
    schemas = eager_schemas()
    assert len(schemas) == 30
    by_id = {schema["function"]["name"]: schema["function"] for schema in schemas}
    assert tools.skill_instructions["log_analysis"] in by_id["log_analysis"]["description"]
    assert by_id["python_exec"]["parameters"]["required"] == ["code"]
    assert tools.active == set()
    assert call(tools, "invoke", id="python_exec", value="print(1)")[1] == "not_loaded"
    assert call(tools, "python_exec", code="print(1)")[1] == "unsupported"


def test_invoke_quotes_one_argument_and_uses_shell(shell, tools):
    value = "a file'; touch surprise; '.log"
    call(tools, "load", id="read_text")
    assert call(tools, "invoke", id="read_text", value=value) == ("shell output", 0)
    assert shlex.split(shell.call_args_list[0].args[0]) == [
        "head",
        "-c",
        "8192",
        "--",
        "./" + value,
    ]


def test_nested_arguments_and_skills_get_specific_feedback(shell, tools):
    assert call(tools, "load", args={"id": "python_exec"})[1] == "schema"
    value = "from pathlib import Path\nprint(Path('.').resolve())"
    assert call(tools, "invoke", args={"id": "python_exec", "code": value})[1] == 0
    assert shlex.split(shell.call_args_list[0].args[0]) == ["python", "-B", "-c", value]
    assert call(tools, "invoke", id="log_analysis", value="build.log")[1] == "skill_only"
    assert call(tools, "invoke", id="python_exec", value={"code": value})[1] == "invalid"
    assert call(tools, "load", id="missing")[1] == "unknown_id"
    assert tools.execute({"name": "invoke", "arguments": "{"})[1] == "bad_json"
    assert shell.call_count == 1


@pytest.mark.parametrize(
    "arguments",
    ["[" * 1500 + "]" * 1500, '{"command":' + "9" * 5000 + "}"],
    ids=["nested", "large-int"],
)
def test_pathological_json_and_unusable_strings_are_recoverable(shell, tools, arguments):
    result = tools.execute({"name": "bash", "arguments": arguments})
    assert result[1] in ("bad_json", "invalid")
    shell.assert_not_called()


@pytest.mark.parametrize("command", ["ls\x00", "ls\ud800"], ids=["nul", "surrogate"])
def test_unusable_command(shell, tools, command):
    assert call(tools, "bash", command=command)[1] == "invalid"
    shell.assert_not_called()


def test_unknown_outcome_blocks_retry_across_entry_points(shell, tools):
    shell.return_value = ("shell output", "unknown_state")
    call(tools, "load", id="python_exec")
    value = "print(1)"
    assert call(tools, "invoke", id="python_exec", value=value)[1] == "unknown_state"
    assert call(tools, "bash", command=shell.call_args_list[0].args[0])[1] == "blocked"
    assert shell.call_count == 1
    shell.return_value = ("shell output", 0)
    assert call(tools, "bash", command="ls")[1] == 0


def test_tail_respects_transport_limit_and_skill_recovery(shell):
    tools = Tools(shell, output_bytes=150)
    call(tools, "load", id="tail_text")
    call(tools, "invoke", id="tail_text", value="task.log")
    assert shlex.split(shell.call_args_list[0].args[0]) == ["tail", "-c", "150", "--", "./task.log"]
    call(tools, "load", id="log_analysis")
    reply, status = call(tools, "invoke", id="log_analysis")
    assert status == "skill_only"
    assert "tail_text" in reply
    assert "bash" in reply
    assert shell.call_count == 1


def test_contract_uses_no_example_project_path(tools):
    reply, status = call(tools, "load", id="inspect_json")
    assert status == "schema"
    assert "config.json" not in reply
    assert "value" in reply

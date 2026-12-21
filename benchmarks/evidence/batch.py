"""Paired refactor runs that apply model-written Python functions in batches."""

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.pilot.sandbox import WRAPPER, Sandbox
from harness.client import Client
from harness.runtime import run

from .common import POLICY, output, save, setup
from .refactor import MAX_REQUESTS, Budget, before, snapshot

SETTINGS = read_config(DEFAULT_CONFIG.with_name("batch.toml"))
RETRY = {
    "format": "Return one complete Python function definition and no prose.",
    "syntax": "The previous function was not valid Python. Return the complete corrected definition.",
    "resolver": "A public check failed for empty strings, source order, key order, or the default. Check presence, and preserve the dictionaries.",
    "delegation": "A public check found that read did not return a fresh call to shared.resolve with the six required arguments.",
    "examples": "A public check failed. The returned dictionary needs exactly the new key and its default value, including an empty default.",
    "execution": "Calling the prior function raised an exception. Review its signature and the available names.",
    "length": "The prior response reached its output limit. Return only the short function.",
    "empty": "The prior response had no Python function. Return the complete definition.",
}

# This trusted adapter accepts source and fixture metadata over stdin. Model code is
# compiled and executed only by this container, never by the experiment controller.
APPLY = r"""import ast
import json
import sys
import types
from pathlib import Path

request = json.load(sys.stdin)
stage, source, modules = (request[key] for key in ("stage", "source", "modules"))
signatures = {
    "resolve": ["cli", "env", "file", "key", "legacy", "default"],
    "read": ["cli", "env", "file"],
    "example": ["KEY", "LEGACY", "DEFAULT"],
}

def reject(category):
    print(category)
    raise SystemExit(10)

try:
    tree = ast.parse(source)
except (SyntaxError, ValueError):
    reject("syntax")
if len(tree.body) != 1 or not isinstance(node := tree.body[0], ast.FunctionDef):
    reject("format")
args = node.args
if (
    node.name != stage or [arg.arg for arg in args.args] != signatures[stage]
    or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
    or args.defaults or node.decorator_list
):
    reject("format")

def function(**globals_):
    exec(compile(tree, "<model>", "exec"), globals_)
    return globals_[stage]

def test_resolve():
    resolve = function()
    examples = [
        (({"new": ""}, {"new": "later"}, {}), ""),
        (({"old": "cli alias"}, {"new": "env"}, {"new": "file"}), "cli alias"),
        (({}, {"new": "env", "old": "env alias"}, {"new": "file"}), "env"),
        (({}, {}, {"old": ""}), ""),
        (({"NEW": "uppercase"}, {}, {}), "fallback"),
    ]
    for provided, expected in examples:
        sources = tuple(dict(value) for value in provided)
        if resolve(*sources, "new", "old", "fallback") != expected or sources != provided:
            reject("resolver")

def test_read():
    shared = types.ModuleType("shared")
    calls = []
    cli, env, file = {}, {}, {}
    read = function(shared=shared, KEY="new", LEGACY="old", DEFAULT="fallback")
    for marker in (object(), object()):
        def resolve(*args):
            calls.append(args)
            return marker
        shared.resolve = resolve
        if read(cli, env, file) is not marker:
            reject("delegation")
    expected = (cli, env, file, "new", "old", "fallback")
    if len(calls) != 2 or any(
        len(call) != len(expected)
        or any(actual is not wanted for actual, wanted in zip(call[:3], expected[:3]))
        or call[3:] != expected[3:]
        for call in calls
    ):
        reject("delegation")

def replacement(path):
    existing = path.read_text()
    readers = [
        item for item in ast.parse(existing).body
        if isinstance(item, ast.FunctionDef) and item.name == "read"
    ]
    if len(readers) != 1 or readers[0].decorator_list:
        reject("delegation")
    old = readers[0]
    lines = existing.splitlines(keepends=True)
    updated = "import shared\n\n" + "".join(
        [*lines[:old.lineno - 1], source + "\n", *lines[old.end_lineno:]]
    )
    ast.parse(updated)
    return updated

def examples():
    example = function()
    if example("new", "old", "") != {"new": ""}:
        reject("examples")
    result = {}
    for name, info in modules.items():
        key, legacy, default = (info[field] for field in ("KEY", "LEGACY", "DEFAULT"))
        value = example(key, legacy, default)
        if value != {key: default}:
            reject("examples")
        result[name] = value
    return json.dumps(result, indent=2) + "\n"

try:
    if stage == "resolve":
        test_resolve()
        files = {Path("shared.py"): source + "\n"}
    elif stage == "read":
        test_read()
        paths = [Path(name + ".py") for name in modules]
        files = {path: replacement(path) for path in paths}
    else:
        files = {Path("examples.json"): examples()}
except Exception:
    reject("execution")

for path, text in files.items():
    temp = path.with_suffix(path.suffix + ".batch-tmp")
    temp.unlink(missing_ok=True)
    temp.write_text(text)
    temp.replace(path)
print("applied")
"""


def model_source(answer):
    """Allow plain source or one Markdown Python fence, with no surrounding prose."""
    source = answer.strip()
    if source.startswith("```"):
        lines = source.splitlines()
        if len(lines) < 3 or lines[0].strip().lower() not in {"```", "```python", "```py"}:
            return ""
        if lines[-1].strip() != "```":
            return ""
        source = "\n".join(lines[1:-1]).strip()
    if not source or "\0" in source:
        return ""
    return source


def apply(box, stage, answer, modules):
    source = model_source(answer)
    if not source:
        return "format"
    data = json.dumps({"stage": stage, "source": source, "modules": modules}).encode()
    try:
        result = box.run(
            [
                "/bin/bash",
                "-c",
                WRAPPER,
                "runner",
                str(POLICY["limits"]["command_seconds"]),
                shlex.join(["python", "-IB", "-c", APPLY]),
                str(POLICY["limits"]["output_bytes"]),
            ],
            data=data,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "unknown_state"
    if result.returncode in (124, 137):
        return "unknown_state"
    last = result.stdout.decode(errors="replace").strip().splitlines()[-1:]
    if result.returncode == 0 and last == ["applied"]:
        return "applied"
    if result.returncode == 10 and last and last[0] in RETRY:
        return last[0]
    return "application_error"


def stage_prompt(task, stage, issue):
    prompt = stage["prompt"] + "\n\nOriginal public task for context:\n" + task.strip()
    if issue:
        prompt += "\n\nPublic check feedback: " + RETRY[issue]
    return (
        prompt
        + "\n\n"
        + SETTINGS["series"]["contract"]
        + "\n"
        + stage["prompt"].split(" as Python")[0]
        + "\n"
    )


def trial(attempt, variant, config, client):
    start = time.monotonic()
    events = []
    stages = []
    print(f"Attempt {attempt} · {variant}", flush=True)
    with Sandbox(POLICY) as box:
        files = snapshot(box)["modules"]
        modules = {name: details["constants"] for name, details in files.items()}
        if len(modules) != 12:
            raise RuntimeError("The initial sandbox does not contain 12 refactor modules")
        budget = Budget(client, box, SETTINGS["series"]["seconds"])
        execute = before if variant == "before" else run
        status = "empty"
        for stage in SETTINGS["stages"]:
            name = stage["id"]
            print(f"Attempt {attempt} · {variant} · {name}", flush=True)
            first = budget.requests
            budget.limit = min(MAX_REQUESTS, first + stage["requests"])
            issue = None
            checks = []

            def emit(event, name=name):
                if len(events) < budget.requests:
                    events.append({**event, "stage": name})

            while budget.requests < budget.limit:
                scoped = {
                    **config,
                    "limits": {**config["limits"], "turns": budget.limit - budget.requests},
                }
                status, answer = execute(
                    stage_prompt(box.task, stage, issue), budget.request, budget.shell, scoped, emit
                )
                status = budget.stop or status
                if status == "final":
                    status = apply(box, name, answer, modules)
                    checks.append(status)
                if status not in RETRY:
                    break
                issue = status
            stages.append(
                {
                    "stage": name,
                    "stop": status,
                    "requests": budget.requests - first,
                    "public": checks,
                }
            )
            if status != "applied":
                break
        if status == "applied":
            status = "final"
        external = box.evaluate()
    return {
        "attempt": attempt,
        "variant": variant,
        "stop": status,
        "seconds": round(time.monotonic() - start, 3),
        "requests": budget.requests,
        "stages": stages,
        "checks": external,
        "passed": status == "final" and external == {"modules": 12, "cases": 840},
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--variant", choices=("before", "after"))
    args = parser.parse_args()
    if args.attempts <= 0:
        parser.error("--attempts must be positive")
    if sum(stage["requests"] for stage in SETTINGS["stages"]) > MAX_REQUESTS:
        parser.error("The configured stages exceed the per-attempt request ceiling")
    config, model, _ = setup()
    config["client"]["reasoning_effort"] = "none"
    client = Client(config["client"])
    with output(args.path, model, config) as stream:
        for attempt in range(1, args.attempts + 1):
            order = ("before", "after") if attempt % 2 else ("after", "before")
            for variant in (args.variant,) if args.variant else order:
                save(stream, trial(attempt, variant, config, client))


if __name__ == "__main__":
    main()

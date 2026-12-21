"""Paired staged runs on the original refactor task in fresh Docker volumes."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.pilot.baseline import bash_tool
from benchmarks.pilot.sandbox import Sandbox
from harness.client import APIError, Client
from harness.runtime import _request, _validated_calls, run

from .common import POLICY, output, save, setup

STEPS = read_config(DEFAULT_CONFIG.with_name("refactor_steps.toml"))
MAX_REQUESTS = 16
SNAPSHOT = """import ast
import json
import stat
from pathlib import Path

def read(path, size=4096):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("not a regular file")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) > size:
        raise ValueError("file too large")
    return raw.decode()

result = {"modules": {}, "samples": {}, "examples": None, "shared": False}
for path in sorted(Path(".").glob("*.py"))[:30]:
    try:
        text = read(path)
        tree = ast.parse(text)
        if path.name == "shared.py":
            result["shared"] = any(
                isinstance(node, ast.FunctionDef) and node.name == "resolve"
                for node in tree.body
            )
            continue
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {"KEY", "LEGACY", "DEFAULT"}:
                        value = node.value.value
                        if isinstance(value, str) and len(value) < 120:
                            constants[target.id] = value
        reader = next(
            (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "read"),
            None,
        )
        delegated = reader is not None and any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "resolve"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "shared"
            for node in ast.walk(reader)
        )
        result["modules"][path.stem] = {"constants": constants, "delegated": delegated}
        if len(result["samples"]) < 1:
            result["samples"][path.name] = text[:780]
    except (OSError, ValueError, SyntaxError):
        if path.name != "shared.py":
            result["modules"][path.stem] = {"invalid": True}
try:
    examples = json.loads(read(Path("examples.json")))
    if isinstance(examples, dict):
        result["examples"] = examples
except (OSError, ValueError, RecursionError):
    pass
print(json.dumps(result))
"""


def snapshot(box):
    result = box.run(["python", "-IB", "-c", SNAPSHOT])
    return json.loads(result.stdout)


def diagnostics(current, originals):
    modules = current["modules"]
    signals = {
        "resolver": [],
        "delegation": [],
        "examples": [],
    }
    if not current["shared"]:
        signals["resolver"].append("shared.py is absent, invalid or lacks a resolve function.")
    for name, info in originals.items():
        record = modules.get(name, {})
        if record.get("constants") != info["constants"]:
            signals["delegation"].append(f"{name}: file or original constants missing or changed.")
        elif not record.get("delegated"):
            signals["delegation"].append(f"{name}: read has no call to shared.resolve.")
    examples = current["examples"]
    if not isinstance(examples, dict) or set(examples) != set(originals):
        signals["examples"].append("examples.json does not have exactly the original module names.")
    else:
        for name, info in originals.items():
            constants = info["constants"]
            if examples[name] != {constants["KEY"]: constants["DEFAULT"]}:
                signals["examples"].append(f"{name}: example does not match the public contract.")
    return signals


def task_prompt(task, step, state, originals, feedback):
    lines = [
        task.strip(),
        f"Current step: {step['task']}",
        "Only work on the current step. Reply briefly when it is complete.",
        "Original module names: " + ", ".join(originals),
    ]
    if step["id"] in {"resolver", "delegation"}:
        for name, source in state["samples"].items():
            lines.append(f"Observed {name} (source excerpt):\n{source}")
    if step["id"] == "examples":
        lines.append("Observed module constants:")
        for name, info in state["modules"].items():
            if name in originals and "constants" in info:
                lines.append(f"{name}: {json.dumps(info['constants'], ensure_ascii=False)}")
    if feedback:
        lines.append("Public checks:\n" + "\n".join(feedback))
    return "\n\n".join(lines)


def before(task, client, shell, config, emit):
    """Run the same stage instructions with the baseline's lone bash tool."""
    policy = POLICY["baseline"]
    messages = [
        {"role": "system", "content": policy["system"]},
        {"role": "user", "content": task},
    ]
    tools = [bash_tool(policy)]
    seen = set()
    for _ in range(config["limits"]["turns"]):
        event, message, error = _request(
            client, messages, tools, config["client"]["max_tokens"], kind="turn"
        )
        try:
            if error:
                return error, ""
            calls = message.get("tool_calls")
            if not calls:
                answer = message.get("content") or ""
                if event["finish"] == "stop" and answer.strip():
                    return "final", answer
                return "empty", ""
            if event["finish"] != "tool_calls":
                return "invalid_tool_call", ""
            calls, error = _validated_calls(calls, seen)
            if error:
                return error, ""
            messages.append(
                {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
            )
            for call in calls:
                fn = call["function"]
                reply, code = _bash_call(fn, shell)
                name = "bash" if fn["name"] == "bash" else "unknown"
                event["calls"].append({"name": name, "exit": code})
                if code == "unknown_state":
                    return code, ""
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": reply})
        finally:
            emit(event)
    return "turn_limit", ""


def _bash_call(fn, shell):
    try:
        args = json.loads(fn["arguments"])
    except (ValueError, RecursionError):
        return "Pass a valid JSON object as arguments.", "bad_json"
    if (
        fn["name"] != "bash"
        or not isinstance(args, dict)
        or set(args) != {"command"}
        or not isinstance(args["command"], str)
        or not args["command"].strip()
        or "\0" in args["command"]
    ):
        return "Pass a nonempty command string to bash.", "invalid"
    return shell(args["command"])


class Budget:
    def __init__(self, client, box, seconds):
        self.client = client
        self.box = box
        self.deadline = time.monotonic() + seconds
        self.requests = 0
        self.limit = 0
        self.stop = None

    def request(self, messages, tools, max_tokens):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            self.stop = "time_limit"
            raise APIError(self.stop)
        if self.requests >= self.limit:
            self.stop = "request_limit"
            raise APIError(self.stop)
        self.requests += 1
        if not isinstance(self.client, Client):
            return self.client(messages, tools, max_tokens)
        original = self.client.timeout
        self.client.timeout = min(original, remaining)
        try:
            return self.client(messages, tools, max_tokens)
        finally:
            self.client.timeout = original

    def shell(self, command):
        if time.monotonic() >= self.deadline:
            self.stop = "time_limit"
            return "Attempt time exhausted. Command not started.", "unknown_state"
        try:
            return self.box.bash(command)
        except subprocess.TimeoutExpired:
            return "Command timed out. Its side effects are unknown.", "unknown_state"


def trial(attempt, variant, config, client):
    start = time.monotonic()
    events = []
    summaries = []
    print(f"Attempt {attempt} · {variant}", flush=True)
    with Sandbox(POLICY) as box:
        initial = snapshot(box)
        originals = initial["modules"]
        if len(originals) != 12:
            raise RuntimeError("The initial sandbox does not contain 12 refactor modules")
        state = initial
        budget = Budget(client, box, STEPS["series"]["seconds"])
        execute = before if variant == "before" else run
        status = "empty"
        for step in STEPS["steps"]:
            stage = step["id"]
            print(f"Attempt {attempt} · {variant} · {stage}", flush=True)
            first = budget.requests
            budget.stop = None
            budget.limit = min(MAX_REQUESTS, first + step["requests"])
            start_events = len(events)

            def emit(event, stage=stage):
                if len(events) < budget.requests:
                    events.append({**event, "stage": stage})

            while budget.requests < budget.limit:
                previous = budget.requests
                signal = diagnostics(state, originals)
                feedback = (
                    [item for entries in signal.values() for item in entries]
                    if stage == "review"
                    else signal[stage]
                    if budget.requests > first
                    else []
                )
                step_config = {
                    **config,
                    "limits": {**config["limits"], "turns": budget.limit - budget.requests},
                }
                status, _ = execute(
                    task_prompt(box.task, step, state, originals, feedback),
                    budget.request,
                    budget.shell,
                    step_config,
                    emit,
                )
                status = budget.stop or status
                if status in {"unknown_state", "api_error", "time_limit", "request_limit"}:
                    break
                if budget.requests == previous:
                    break
                state = snapshot(box)
                checks = diagnostics(state, originals)
                pending = any(checks.values()) if stage == "review" else bool(checks[stage])
                if status == "final" and not pending:
                    break
            checks = diagnostics(state, originals)
            summaries.append(
                {
                    "stage": stage,
                    "stop": status,
                    "requests": budget.requests - first,
                    "recorded": len(events) - start_events,
                    "public_issues": (
                        sum(len(entries) for entries in checks.values())
                        if stage == "review"
                        else len(checks[stage])
                    ),
                }
            )
            if status in {"unknown_state", "api_error", "time_limit"}:
                break
        checks = box.evaluate()
    return {
        "attempt": attempt,
        "variant": variant,
        "stop": status,
        "seconds": round(time.monotonic() - start, 3),
        "requests": budget.requests,
        "stages": summaries,
        "checks": checks,
        "passed": status == "final" and checks == {"modules": 12, "cases": 840},
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--attempts", type=int, default=STEPS["series"]["attempts"])
    parser.add_argument("--variant", choices=("before", "after"))
    args = parser.parse_args()
    if args.attempts <= 0:
        parser.error("--attempts must be positive")
    if sum(step["requests"] for step in STEPS["steps"]) > MAX_REQUESTS:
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

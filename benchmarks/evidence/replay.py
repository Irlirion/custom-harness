"""Measure final retrieval from matched scripted histories with and without compaction."""

import argparse
import json
import random
import time
from pathlib import Path

from harness.runtime import _request, run
from harness.tools import Tools

from .common import SETTINGS, output, save, setup
from .incident import fixture


def _call(index, name, arguments):
    return {
        "type": "function",
        "id": f"replay_{index}",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _shared_prefix(left, right):
    for index, (old, new) in enumerate(zip(left, right, strict=False)):
        if old != new:
            return index
    return min(len(left), len(right))


def _terminal(client, messages, tools, max_tokens):
    response = client(messages, tools, max_tokens)
    choices = response.get("choices") if isinstance(response, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        message = choice.get("message")
        if isinstance(message, dict) and message.get("tool_calls"):
            # The final request is read-only. Retain the actual usage and finish reason.
            return {**response, "choices": [{**choice, "message": {"role": "assistant"}}]}
    return response


def diversify(files, seed):
    """Replace repetitive lines with deterministic combinations of build observations."""
    rng = random.Random(seed)
    components = [
        "cache",
        "index",
        "parser",
        "database",
        "config",
        "registry",
        "reader",
        "writer",
        "compiler",
    ]
    steps = [
        "upload",
        "integration",
        "review",
        "cleanup",
        "deployment",
        "backup",
        "migration",
        "setup",
    ]
    states = ["finished", "pending", "started", "queued", "checked", "skipped"]
    for name, text in files.items():
        first, *body, last = text.splitlines()
        rows = [
            f"{rng.choice(components)} {rng.choice(steps)} {rng.choice(states)} on node {i}"
            for i in range(len(body))
        ]
        files[name] = "\n".join([first, *rows, last, ""])


class Replay:
    def __init__(self, seed, config, varied):
        self.files, self.task, self.first, self.last = fixture(seed)
        if varied:
            diversify(self.files, seed)
        self.numbers = {"reads": [], "received_bytes": 0}
        self.config = config
        self.calls = [
            _call(0, "search", {"query": "log_analysis"}),
            _call(1, "load", {"id": "log_analysis"}),
            *(_call(i, "bash", {"command": f"cat {name}"}) for i, name in enumerate(self.files, 2)),
        ]
        self.tools = Tools(self.shell, output_bytes=config["limits"].get("output_bytes"))
        self.history = [
            {"role": "system", "content": config["agent"]["system"]},
            {"role": "user", "content": self.task},
        ]
        for call, expected in zip(
            self.calls, ("search", "skill", *([0] * len(self.files))), strict=True
        ):
            text, status = self.tools.execute(call["function"])
            if status != expected:
                raise ValueError(f"Scripted tool call returned {status}, expected {expected}")
            if expected == "search" and "log_analysis" not in {
                hit["id"] for hit in json.loads(text)
            }:
                raise ValueError("Scripted search could not discover log_analysis")
            self.history.extend(
                [
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": call["id"], "content": text},
                ]
            )
        if len(self.tools.visible) != 4:
            raise ValueError("Expected the four production tool schemas")
        self.final_messages = []
        self.compactions = []
        self.prefixes = []
        self.events = []
        self.next_call = 0

    def shell(self, command):
        name = command.removeprefix("cat ")
        if name == command or name not in self.files:
            raise ValueError("Unexpected command in scripted replay")
        text = self.files[name]
        self.numbers["reads"].append(name)
        self.numbers["received_bytes"] += len(text.encode("utf-8"))
        return text, 0

    def before(self, client):
        self.final_messages = self.history
        event, message, error = _request(
            lambda messages, tools, limit: _terminal(client, messages, tools, limit),
            self.history,
            self.tools.visible,
            self.config["client"]["max_tokens"],
            kind="turn",
        )
        self.events.append(event)
        if error:
            return error, ""
        answer = message.get("content") or ""
        if event["finish"] != "stop":
            return "invalid_response", ""
        return ("final" if answer.strip() else "empty"), answer

    def after(self, client):
        self.numbers = {"reads": [], "received_bytes": 0}
        previous = []
        current = []
        live = False

        def scripted(messages, schemas, max_tokens):
            nonlocal current, live
            if not schemas:
                return client(messages, schemas, max_tokens)
            if schemas != self.tools.visible:
                raise ValueError("Tool schemas changed during replay")
            current = messages
            live = self.next_call == len(self.calls)
            if live:
                self.final_messages = messages
                return _terminal(client, messages, schemas, max_tokens)
            call = self.calls[self.next_call]
            self.next_call += 1
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                    }
                ]
            }

        def emit(event):
            nonlocal previous
            if event["kind"] == "summary":
                self.events.append(event)
                return
            stable = _shared_prefix(previous, current)
            if event["compacted"]:
                self.compactions.append(event["compaction"])
            elif stable != len(previous):
                raise ValueError("Replay history changed without compaction")
            reference = _shared_prefix(current, self.history)
            if reference < 2:
                raise ValueError("System prompt or task changed")
            if not self.compactions and reference != len(current):
                raise ValueError("Uncompacted replay diverged from control")
            self.prefixes.append(stable)
            previous = current
            if live:
                self.events.append(event)

        return run(self.task, scripted, self.shell, self.config, emit)


def trial(seed, variant, config, client, *, varied=False):
    replay = Replay(seed, config, varied)
    start = time.monotonic()
    stop, answer = replay.before(client) if variant == "before" else replay.after(client)
    elapsed = time.monotonic() - start
    visible = "\n".join(str(message.get("content") or "") for message in replay.final_messages)
    return {
        "experiment": "replay",
        "varied": varied,
        "seed": seed,
        "variant": variant,
        "stop": stop,
        "seconds": round(elapsed, 3),
        **replay.numbers,
        "ordered": replay.numbers["reads"] == list(replay.files),
        "first": replay.first in answer,
        "last": replay.last in answer,
        "exact": answer.strip() == f"{replay.first} {replay.last}",
        "first_in_prompt": replay.first in visible,
        "last_in_prompt": replay.last in visible,
        "control_messages": len(replay.history),
        "final_messages": len(replay.final_messages),
        "final_control_prefix": _shared_prefix(replay.history, replay.final_messages),
        "unchanged_prefixes": replay.prefixes,
        "compactions": len(replay.compactions),
        "compaction_details": replay.compactions,
        "events": replay.events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--varied", action="store_true")
    args = parser.parse_args()
    config, model, client = setup()
    with output(args.path, model, config) as stream:
        for index, seed in enumerate(SETTINGS["series"]["seeds"]):
            order = ("before", "after") if index % 2 == 0 else ("after", "before")
            for variant in order:
                save(stream, trial(seed, variant, config, client, varied=args.varied))


if __name__ == "__main__":
    main()

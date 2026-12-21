"""Paired refactor runs with the original task and a fresh Docker volume per variant."""

import argparse
import subprocess
import time
from pathlib import Path

from benchmarks.pilot.baseline import baseline
from benchmarks.pilot.sandbox import Sandbox
from harness.client import APIError
from harness.runtime import _usage, run

from .common import POLICY, output, save, setup


class UnknownCommandOutcome(Exception):
    """Stop the original loop before it can repeat an uncertain command."""


class Control:
    def __init__(self, box, client, max_tokens):
        self.box = box
        self.task = box.task
        self.client = client
        self.max_tokens = max_tokens

    def request(self, messages, tools):
        response = self.client(messages, tools, self.max_tokens)
        if not isinstance(response, dict):
            raise APIError("invalid_response")
        return {**response, "usage": _usage(response)}

    def bash(self, command):
        reply, status = execute(self.box, command)
        if status == "unknown_state":
            raise UnknownCommandOutcome
        return reply, status


def execute(box, command):
    try:
        return box.bash(command)
    except subprocess.TimeoutExpired:
        return "Command timed out. Its side effects are unknown.", "unknown_state"


def trial(attempt, variant, config, client):
    events = []
    print(f"Attempt {attempt} · {variant}", flush=True)
    with Sandbox(POLICY) as box:
        start = time.monotonic()
        if variant == "before":
            control = Control(box, client, config["client"]["max_tokens"])
            policy = {**POLICY, "limits": {**POLICY["limits"], "turns": config["limits"]["turns"]}}
            try:
                status = baseline(control.request, control, policy, events)
            except APIError as exc:
                status = exc.reason
                events.append({"kind": "rejected", "reason": status, "usage": None})
            except UnknownCommandOutcome:
                status = "unknown_state"
                events[-1]["calls"].append({"exit": status})
        else:
            status, _ = run(
                box.task, client, lambda command: execute(box, command), config, events.append
            )
        seconds = round(time.monotonic() - start, 3)
        checks = box.evaluate()
    return {
        "attempt": attempt,
        "variant": variant,
        "stop": status,
        "seconds": seconds,
        "checks": checks,
        "passed": status == "final" and checks == {"modules": 12, "cases": 840},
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
    config, model, client = setup()
    with output(args.path, model, config) as stream:
        for attempt in range(1, args.attempts + 1):
            order = ("before", "after") if attempt % 2 else ("after", "before")
            for variant in (args.variant,) if args.variant else order:
                save(stream, trial(attempt, variant, config, client))


if __name__ == "__main__":
    main()

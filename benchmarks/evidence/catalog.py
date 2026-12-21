"""Verify lazy extension discovery, loading and invocation on three sandbox tasks."""

import argparse
import json
import random
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from benchmarks.pilot.sandbox import SEED, Sandbox
from benchmarks.schema import definitions
from harness.runtime import run
from harness.tools import CATALOG

from .common import POLICY, SETTINGS, output, save, setup


def eager_schemas():
    """Project every description into a native schema for prompt size measurements."""
    with CATALOG.open("rb") as stream:
        catalog = tomllib.load(stream)
    skills = {
        key: {"description": f"{entry['description']} {entry['instructions']}", "fields": {}}
        for key, entry in catalog["skills"].items()
    }
    tools = definitions(
        {
            key: {"description": entry["description"], "fields": {entry["field"]: "string"}}
            for key, entry in catalog["tools"].items()
        }
    )
    for schema in tools:
        fn = schema["function"]
        entry = catalog["tools"][fn["name"]]
        fn["parameters"]["properties"][entry["field"]]["description"] = entry["argument"].replace(
            "{bytes}", str(entry.get("byte_limit", ""))
        )
    return definitions(skills) + tools


@dataclass(frozen=True)
class Case:
    name: str
    task: str
    skill: str
    tool: str
    filename: str
    content: str
    expected: str


def fixture(seed):
    rng = random.Random(seed)
    incident, version, ticket = (
        f"{prefix}-{rng.randrange(100000, 1000000)}" for prefix in ("INC", "VER", "JOB")
    )
    log = "2026-01-15T00:00:00 INFO health check passed\n"
    return [
        Case(
            "incident",
            "Find the INCIDENT value in alerts.log. "
            "Choose a skill for extracting evidence from logs and a tool for reading a text file.",
            "log_analysis",
            "read_text",
            "alerts.log",
            log + f"2026-01-15T00:00:01 ERROR INCIDENT={incident}\n",
            incident,
        ),
        Case(
            "version",
            "Validate settings.json as JSON, then return the value at release.version. "
            "Choose a skill for configuration and a tool for validating JSON.",
            "config_change",
            "inspect_json",
            "settings.json",
            json.dumps({"release": {"version": version}, "archive": {"version": "OLD-000000"}}),
            version,
        ),
        Case(
            "last_ticket",
            "Return the FAILED ticket from the end of build.log. "
            "Choose a skill for log evidence and a tool for reading the end of a file.",
            "log_analysis",
            "tail_text",
            "build.log",
            log * 240 + f"2026-01-15T00:04:00 ERROR FAILED={ticket}\n",
            ticket,
        ),
    ]


def _json(text):
    try:
        return json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return None


class Observer:
    """Check acknowledged tool results observed on real model requests."""

    def __init__(self, client, case):
        self.client = client
        self.case = case
        self.seen = set()
        self.discovered = set()
        self.skill_loaded = False
        self.tool_loaded = False
        self.invoked = False
        self.actions = []

    def __call__(self, messages, tools, max_tokens):
        calls = {}
        for msg in messages:
            if msg["role"] == "assistant":
                calls.update({call["id"]: call["function"] for call in msg.get("tool_calls") or []})
            elif msg["role"] == "tool":
                key = msg["tool_call_id"]
                if key in calls and key not in self.seen:
                    self.seen.add(key)
                    self._observe(calls[key], msg["content"])
        return self.client(messages, tools, max_tokens)

    def _observe(self, fn, reply):
        case = self.case
        if fn["name"] == "search":
            hits = _json(reply)
            if isinstance(hits, list):
                for hit in hits:
                    key = hit.get("id") if isinstance(hit, dict) else None
                    if key in (case.skill, case.tool) and key not in self.discovered:
                        self.discovered.add(key)
                        self.actions.append({"name": "search", "id": key})
        elif fn["name"] == "load":
            if case.skill in self.discovered and reply.startswith(f"Skill {case.skill}."):
                self.skill_loaded = True
                self.actions.append({"name": "load", "id": case.skill})
            if case.tool in self.discovered and reply.startswith(f"Tool {case.tool}."):
                self.tool_loaded = True
                self.actions.append({"name": "load", "id": case.tool})
        elif fn["name"] == "invoke" and self.skill_loaded and self.tool_loaded:
            args = _json(fn["arguments"])
            if not isinstance(args, dict):
                return
            nested = args.get("args")
            key = args.get("id")
            if key is None and isinstance(nested, dict):
                key = nested.get("id")
            if key == case.tool and reply.startswith("Exit code: 0\n") and case.expected in reply:
                self.invoked = True
                self.actions.append({"name": "invoke", "id": case.tool})


def trial(case, config, client):
    observer = Observer(client, case)
    events = []
    task = (
        case.task
        + " Use search to discover the skill and the executable tool. Load both, then use invoke."
        + " Return only the requested value."
    )
    with Sandbox(POLICY) as box:
        files = {case.filename: case.content}
        box.run(["python", "-IB", "-c", SEED], data=json.dumps(files).encode())
        start = time.monotonic()
        status, answer = run(task, observer, box.bash, config, events.append)
        elapsed = round(time.monotonic() - start, 3)
    exact = status == "final" and answer.strip() == case.expected
    return {
        "case": case.name,
        "skill": case.skill,
        "tool": case.tool,
        "stop": status,
        "seconds": elapsed,
        "actions": observer.actions,
        "skill_loaded": observer.skill_loaded,
        "tool_loaded": observer.tool_loaded,
        "invoked": observer.invoked,
        "contains": case.expected in answer,
        "exact": exact,
        "passed": observer.invoked and exact,
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    config, model, client = setup()
    seed = SETTINGS["series"]["seeds"][0]
    passed = True
    with output(args.path, model, config) as stream:
        for case in fixture(seed):
            row = trial(case, config, client)
            save(stream, {"seed": seed, **row})
            passed &= row["passed"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

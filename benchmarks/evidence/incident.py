"""Paired end-to-end runs on linked, procedurally generated CI reports."""

import argparse
import json
import random
import time
from pathlib import Path

from benchmarks.pilot.baseline import baseline
from benchmarks.pilot.sandbox import SEED, Sandbox
from harness.client import APIError
from harness.runtime import run
from harness.tools import Tools

from .catalog import eager_schemas
from .common import POLICY, SETTINGS, output, save, setup


def fixture(seed):
    rng = random.Random(seed)
    spec = SETTINGS["incident"]
    names = [f"log{i}.txt" for i in rng.sample(range(1000, 10000), spec["count"])]
    first, last = f"I{rng.randrange(100000, 999999)}", f"R{rng.randrange(100000, 999999)}"
    files = {}
    for i, name in enumerate(names):
        header = f"INCIDENT: {first}" if not i else f"Report {i + 1}"
        lines = [
            f"check {j:03} worker {rng.randrange(10, 99)} validation ok"
            for j in range(spec["lines"])
        ]
        footer = f"NEXT: {names[i + 1]}" if i + 1 < len(names) else f"DONE RELEASE: {last}"
        files[name] = "\n".join([header, *lines, footer]) + "\n"
    return files, spec["task"].format(count=len(names), first=names[0]), first, last


class Recorder:
    """Observe only markers actually emitted by the sandbox and terminal answer."""

    def __init__(self, box, client, files):
        self.box, self.client, self.files = box, client, files
        self.reads = []
        self.final = ""
        self.bytes = 0

    def bash(self, command):
        reply, code = self.box.bash(command)
        self.bytes += len(reply.encode())
        for name, text in self.files.items():
            if text.strip() in reply:
                self.reads.append(name)
        return reply, code

    def before(self, messages, tools):
        response = self.client(messages, tools, self.limit)
        self.final = response["choices"][0]["message"].get("content") or ""
        return response


def trial(seed, version, config, client):
    files, task, first, last = fixture(seed)
    events = []
    with Sandbox(POLICY) as box:
        box.run(["python", "-IB", "-c", SEED], data=json.dumps(files).encode())
        recorder = Recorder(box, client, files)
        recorder.task = task
        recorder.limit = config["client"]["max_tokens"]
        start = time.monotonic()
        if version == "before":
            try:
                status = baseline(recorder.before, recorder, POLICY, events)
            except APIError as exc:
                status = exc.reason
                events.append({"kind": "rejected", "reason": status})
            answer = recorder.final
        else:
            status, answer = run(task, client, recorder.bash, config, events.append)
        elapsed = round(time.monotonic() - start, 3)
    sequence = list(dict.fromkeys(recorder.reads))
    return {
        "seed": seed,
        "variant": version,
        "stop": status,
        "seconds": elapsed,
        "reads": sequence,
        "received_bytes": recorder.bytes,
        "ordered": sequence == list(files),
        "first": first in answer,
        "last": last in answer,
        "exact": answer.strip() == f"{first} {last}",
        "events": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    config, model, client = setup()
    with output(args.path, model, config) as stream:
        tools = Tools(None)
        messages = [
            {"role": "system", "content": config["agent"]["system"]},
            {"role": "user", "content": fixture(0)[1]},
        ]
        for name, schemas in [
            ("lazy", tools.visible),
            ("eager", [tools.visible[0], *eager_schemas()]),
        ]:
            result = client(messages, schemas, 1)
            save(stream, {"catalog": name, "schemas": len(schemas), "usage": result["usage"]})
        for i, seed in enumerate([99] if args.probe else SETTINGS["series"]["seeds"]):
            order = ["before", "after"] if i % 2 == 0 else ["after", "before"]
            for version in order:
                save(stream, trial(seed, version, config, client))


if __name__ == "__main__":
    main()

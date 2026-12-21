"""Run each candidate in a fresh Docker volume and keep only numerical evidence."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, Client, benchmark_config, read_config

from .baseline import baseline
from .improved import improved
from .sandbox import Sandbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", choices=["A", "P"], required=True)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--attempts", type=int)
    parser.add_argument("--no-reasoning", action="store_true")
    args = parser.parse_args()
    client = Client(**benchmark_config(args.config)["client"])
    settings = read_config(DEFAULT_CONFIG.with_name("pilot.toml"))
    if args.no_reasoning:
        client.settings["reasoning_effort"] = "none"
    if args.max_tokens is not None:
        if not 0 < args.max_tokens < client.instance()["config"]["context_length"]:
            parser.error("invalid output budget")
        client.settings["max_tokens"] = args.max_tokens
    if args.attempts is not None:
        if args.attempts < 1:
            parser.error("attempts must be positive")
        settings["limits"]["attempts"] = args.attempts
    run = baseline if args.variant == "A" else improved
    metadata = {
        "model": client.instance(),
        "client": client.settings,
        "limits": settings["limits"],
        "variant": args.variant,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        print(json.dumps(metadata), file=stream, flush=True)
        for trial in range(settings["limits"]["attempts"]):
            client.instance()
            events = []
            with Sandbox(settings) as box:
                start = time.monotonic()
                stop = run(client, box, settings, events)
                seconds = round(time.monotonic() - start, 3)
                checks = box.evaluate()
            row = {
                "trial": trial,
                "seconds": seconds,
                "stop": stop,
                "checks": checks,
                "events": events,
            }
            print(json.dumps(row), file=stream, flush=True)
            print(trial, stop, checks, seconds, flush=True)


if __name__ == "__main__":
    main()

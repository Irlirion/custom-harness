"""Run one preloaded profile in sequence. Preserve negative results for inspection."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .client import Client, benchmark_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--server-version", required=True)
    args = parser.parse_args()
    client = Client(**benchmark_config(args.config)["client"])
    metadata = {
        "model": client.instance(),
        "settings": client.settings,
        "seed": args.seed,
        "server_version": args.server_version,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def launch(module, *flags, output=None):
        command = [sys.executable, "-m", f"benchmarks.{module}", "--config", args.config, *flags]
        process = subprocess.run(command, stdout=output, check=False)
        if process.returncode not in (0, 1):
            raise SystemExit(process.returncode)
        return process.returncode

    gate = 0
    for variant, flags in (("original", []), ("concise", ["--concise"])):
        path = args.output / f"{variant}.jsonl"
        with path.open("x") as stream:
            status = launch("function_calling", *flags, output=stream)
        if variant == "concise":
            gate = status
        with path.open() as stream:
            summary = subprocess.run(
                [sys.executable, "-m", "benchmarks.report", "--config", args.config],
                stdin=stream,
                check=False,
            )
        if summary.returncode != status:
            raise SystemExit("Incomplete or inconsistent FC0 series")
    status = gate | launch(
        "l1",
        args.output / "l1.jsonl",
        "--seed",
        str(args.seed),
        "--server-version",
        args.server_version,
    )
    status |= launch("telemetry", args.output / "cache.json")
    status |= launch("responses", args.output / "responses.json")
    return status


if __name__ == "__main__":
    sys.exit(main())

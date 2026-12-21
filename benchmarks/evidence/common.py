"""Experiment adapters. Production code has no dependency on this package."""

import json
import subprocess
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, benchmark_config, read_config
from benchmarks.client import Client as LocalClient
from harness.client import Client
from harness.runtime import load_config

SETTINGS = read_config(DEFAULT_CONFIG.with_name("evidence.toml"))
POLICY = read_config(DEFAULT_CONFIG.with_name("pilot.toml"))


def setup():
    config = load_config()
    profile = benchmark_config(DEFAULT_CONFIG.with_name(SETTINGS["series"]["profile"]))
    model = LocalClient(**profile["client"]).instance()
    if model["id"] != config["client"]["model"] or (
        model["config"]["context_length"] != config["context"]["context_length"]
    ):
        raise ValueError("Wrong active profile")
    config["limits"]["turns"] = SETTINGS["series"]["turns"]
    return config, model, Client(config["client"])


def output(path: Path, model, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("x")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(
        json.dumps(
            {
                "revision": revision,
                "model": model,
                "client": config["client"],
                "limits": config["limits"],
                "context": config["context"],
            }
        ),
        file=stream,
        flush=True,
    )
    return stream


def save(stream, row):
    print(json.dumps(row), file=stream, flush=True)
    print({k: v for k, v in row.items() if k not in ("events", "commands")}, flush=True)

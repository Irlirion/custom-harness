"""Measure prefix reuse and phase telemetry without persisting generated content."""

import argparse
import json
import random
import secrets
import statistics
import time
import urllib.request
from pathlib import Path

from .client import DEFAULT_CONFIG, Client, benchmark_config, fetch


def cached(usage):
    value = (usage.get("input_tokens_details") or {}).get("cached_tokens")
    if value is not None and not 0 <= value <= usage["input_tokens"]:
        raise ValueError("invalid cached token count")
    return value


def measure(client, prompt, limit):
    body = {
        "model": client.settings["model"],
        "input": prompt,
        "max_output_tokens": limit,
        "store": False,
    }
    start = time.monotonic()
    response = fetch(client.base + "/v1/responses", client.timeout, body)
    usage = response["usage"]
    return {
        "input": usage["input_tokens"],
        "cached": cached(usage),
        "output": usage["output_tokens"],
        "seconds": round(time.monotonic() - start, 4),
    }


def stream(client, prompt, limit):
    body = {
        "model": client.settings["model"],
        "input": prompt,
        "stream": True,
        "max_output_tokens": limit,
        "store": False,
    }
    req = urllib.request.Request(
        client.base + "/api/v1/chat",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=client.timeout) as response:
        for line in response:
            if line.startswith(b"data:"):
                yield time.monotonic(), json.loads(line[5:])


def phase(events):
    start = end = last = progress = stats = None
    for timestamp, event in events:
        match event["type"]:
            case "prompt_processing.start":
                start = timestamp
            case "prompt_processing.progress":
                last, progress = timestamp, event["progress"]
            case "prompt_processing.end":
                end = timestamp
            case "chat.end":
                stats = event["result"]["stats"]
    if not stats:
        raise ValueError("missing chat.end")
    elapsed = end - start if end is not None and start is not None else None
    rate = None
    if start is not None and last is not None and last > start and progress:
        rate = stats["input_tokens"] * progress / (last - start)
    return {**stats, "prefill_seconds": elapsed, "progress": progress, "progress_rate": rate}


def summarize(groups):
    wins = 0
    ratios = {}
    for group in groups:
        if len({item["input"] for item in group.values()}) != 1:
            raise ValueError("input lengths differ")
        repeat, control = group["repeat"]["cached"], group["control"]["cached"]
        if repeat is not None and control is not None:
            wins += repeat > control
    for key in ("prime", "repeat", "control"):
        counts = [group[key]["cached"] for group in groups]
        total = sum(group[key]["input"] for group in groups)
        ratios[key] = None if None in counts else sum(counts) / total
    return {"wins": wins, "ratios": ratios}


def collect(client, settings, seed):
    rng = random.Random(seed)
    lengths = settings["lengths"]
    groups = {length: [] for length in lengths}
    phases = []
    for block in range(settings["blocks"]):
        for length in rng.sample(lengths, len(lengths)):
            tag = f"{seed:010d} {block:03d} {length:05d}"
            body = tag + settings["word"] * length + settings["tail"]
            prompts = {
                "prime": "A " + body + " A",
                "repeat": "A " + body + " B",
                "control": "B " + body + " B",
            }
            order = ["prime", *rng.sample(["repeat", "control"], 2)]
            group = {key: measure(client, prompts[key], settings["cache_output"]) for key in order}
            groups[length].append(group)
            print(length, [group[key]["cached"] for key in prompts], flush=True)
        prompt = f"C {seed:010d} {block:03d}" + settings["word"] * min(lengths) + settings["tail"]
        phases.append(phase(stream(client, prompt, settings["phase_output"])))
    return groups, phases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = benchmark_config(args.config)
    client = Client(**config["client"])
    settings = config["telemetry"]
    seed = secrets.randbits(32)
    result = {"seed": seed, "model": client.instance(), "settings": settings}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        groups, phases = collect(client, settings, seed)
        result.update(groups=groups, phases=phases)
        json.dump(result, output, indent=2)
        output.write("\n")
    for length, records in groups.items():
        summary = summarize(records)
        print(length, summary, "confirmed", summary["wins"] >= settings["min_wins"])
    for key in (
        "input_tokens",
        "progress_rate",
        "tokens_per_second",
        "time_to_first_token_seconds",
    ):
        values = [row.get(key) for row in phases]
        print(key, statistics.median(values) if None not in values else "N/A")


if __name__ == "__main__":
    main()

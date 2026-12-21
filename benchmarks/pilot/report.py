"""Recompute task success and request costs from a complete pilot file."""

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.refactor.verify import cases


def summarize(rows):
    header, *attempts = rows
    if [r["trial"] for r in attempts] != list(range(header["limits"]["attempts"])):
        raise ValueError("Incomplete pilot")
    events = [event for row in attempts for event in row["events"]]
    usage = [event.get("usage") or {} for event in events]
    costs = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        costs[key] = (
            sum(item[key] for item in usage) if all(key in item for item in usage) else None
        )
    modules = read_config(DEFAULT_CONFIG.with_name("refactor.toml"))["modules"]
    expected = sum(1 for params in modules.values() for _ in cases(*params))
    success = sum(
        r["stop"] == "final" and r["checks"] == {"modules": len(modules), "cases": expected}
        for r in attempts
    )
    return {
        "variant": header["variant"],
        "success": success,
        "attempts": len(attempts),
        "stops": dict(Counter(r["stop"] for r in attempts)),
        "requests": len(events),
        "summaries": sum(event.get("kind") == "summary" for event in events),
        "calls": dict(
            Counter(call.get("name", "bash") for event in events for call in event.get("calls", []))
        ),
        "seconds": round(sum(r["seconds"] for r in attempts), 3),
        "tokens_per_success": costs["total_tokens"] / success
        if success and costs["total_tokens"] is not None
        else None,
        **costs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        with path.open() as stream:
            print(json.dumps(summarize([json.loads(line) for line in stream])))

"""Summarize one complete FC0 series from JSONL on stdin."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .client import DEFAULT_CONFIG
from .protocol import accepted, load_protocol


def summarize(rows, config=DEFAULT_CONFIG):
    _, fixture, trials = load_protocol(config)
    cases = fixture["cases"]
    passed = accepted(rows, cases, trials)
    for case in [*cases, "all"]:
        attempts = [r for r in rows if case == "all" or r["case"] == case]
        steps = [step for r in attempts for step in r["steps"]]
        ok = sum(r["ok"] for r in attempts)
        errors = Counter(r["error"] for r in attempts if not r["ok"])
        usage = [s.get("usage") or {} for s in steps]
        counts = [
            sum(u[key] for u in usage) if all(key in u for u in usage) else "N/A"
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        ]
        print(
            case,
            f"{ok}/{len(attempts)}",
            len(steps),
            *counts,
            round(sum(s["seconds"] for s in steps), 2),
            dict(errors),
        )
    return passed


if __name__ == "__main__":
    print("case success requests input output total seconds errors")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    try:
        passed = summarize([json.loads(line) for line in sys.stdin], parser.parse_args().config)
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print("FC0", "PASS" if passed else "FAIL")
    sys.exit(int(not passed))

"""Offline evaluator. Reconstruct the gold data and replay each observed tool call."""

import json
import sys
from collections import defaultdict

from benchmarks.client import validate

from .dataset import generate


def evaluate(task, steps, fixture, settings):
    if not 0 < len(steps) <= settings["max_turns"]:
        raise ValueError("invalid_turn_count")
    registry = task.registry(fixture, settings)
    target = task.target.id if task.target else None
    seen, active = set(), set()
    discovered = loaded = scope_error_seen = missed = obtained = False
    invoked = False
    final = None
    for index, step in enumerate(steps):
        if final is not None:
            raise ValueError("event_after_final")
        if "failure" in step:
            if index != len(steps) - 1:
                raise ValueError("event_after_failure")
            break
        call = validate(step, step["finish"], seen)
        if call is None:
            final = step["content"].strip()
            continue
        fn = call["function"]
        reply = registry.execute(fn["name"], fn["arguments"])
        if step["reply_id"] != call["id"] or reply != step["reply"]:
            raise ValueError("inconsistent_reply")
        if "matches" in reply:
            query = json.loads(fn["arguments"])["query"]
            if index == 0 and query.strip() == task.alias and not reply["matches"]:
                missed = True
            if any(item["id"] == target for item in reply["matches"]):
                discovered = True
        if "parameters" in reply:
            active.add(reply["id"])
            if discovered and reply["id"] == target:
                loaded = True
        if fn["name"] != "invoke":
            continue
        invoked = True
        if "value" not in reply and reply.get("error") != "scope_required":
            continue
        args = json.loads(fn["arguments"])
        if args["id"] not in active:
            raise ValueError("unauthorized_execution")
        if args["id"] != target or not loaded:
            continue
        if reply.get("error") == "scope_required":
            scope_error_seen = True
        elif task.scope == "" or scope_error_seen:
            key = f"{task.scope}/{task.record}" if task.scope else task.record
            obtained |= args["args"] == {"name": key} and reply["value"] == task.target.value
    if task.target is None:
        action = missed and not invoked and not active
        expected = fixture["missing"]
    else:
        action = obtained and (task.case != "retry" or missed)
        expected = task.target.value
    return action, final == expected


def report(rows):
    header, *attempts = rows
    config, fixture = header["settings"], header["fixture"]
    tasks = generate(header["seed"], fixture, config)
    groups = defaultdict(list)
    for task, row in zip(tasks, attempts, strict=True):
        if (row["case"], row["block"]) != (task.case, task.block):
            raise ValueError("unexpected_task")
        groups[task.case].append(evaluate(task, row["steps"], fixture, config))
    total = 0
    passed = True
    print("case attempts actions exact_final both")
    for case, outcomes in sorted(groups.items()):
        actions, finals = zip(*outcomes, strict=True)
        successes = sum(map(all, outcomes))
        total += successes
        passed &= successes >= config["min_per_case"]
        print(case, len(outcomes), sum(actions), sum(finals), successes)
    steps = [s for row in attempts for s in row["steps"]]
    print("requests", len(steps))
    if all("seconds" in step for step in steps):
        print("request_seconds", round(sum(step["seconds"] for step in steps), 3))
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        counts = [(s.get("usage") or {}).get(key) for s in steps]
        print(key, "N/A" if None in counts else sum(counts))
    passed &= total >= config["min_total"]
    print("PASS" if passed else "FAIL", total, "/", len(attempts))
    return int(not passed)


def main():
    try:
        return report([json.loads(line) for line in sys.stdin])
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        print("Invalid evidence:", error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

"""Summarize incident and refactor JSONL evidence without replaying requests."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def _usage(events, requests=None):
    rows = [event.get("usage") for event in events]
    requests = len(rows) if requests is None else requests
    valid = {
        token: [
            row[token]
            for row in rows
            if isinstance(row, dict) and type(row.get(token)) is int and row[token] >= 0
        ]
        for token in ("prompt_tokens", "completion_tokens")
    }
    complete = sum(
        isinstance(row, dict)
        and all(type(row.get(token)) is int and row[token] >= 0 for token in valid)
        for row in rows
    )
    return {
        "total_tokens": sum(sum(values) for values in valid.values())
        if complete == requests
        else None,
        "requests": requests,
        "requests_without_complete_usage": requests - complete,
        "requests_without_events": requests - len(rows),
        **{
            token: sum(values) if values or requests == 0 else None
            for token, values in valid.items()
        },
    }


def _variant(rows, series):
    requests = 0
    compactions = 0
    events = []
    for row in rows:
        observed = row["events"]
        if not isinstance(observed, list) or any(
            not isinstance(event, dict)
            or event.get("kind", "turn") not in {"turn", "summary", "rejected"}
            for event in observed
        ):
            raise ValueError("invalid request events")
        count = row.get("requests", len(observed))
        if type(count) is not int or count < len(observed):
            raise ValueError("invalid request count")
        compacted = row.get(
            "compactions", sum(event.get("compacted") is True for event in observed)
        )
        if type(compacted) is not int or compacted < 0:
            raise ValueError("invalid compaction count")
        compactions += compacted
        events.extend(observed)
        requests += count
    report = {
        "attempts": len(rows),
        "passed": sum(
            row["stop"] == "final" and row["ordered"] and row["exact"]
            if series in ("incident", "replay")
            else row["passed"]
            for row in rows
        ),
        "seconds": round(sum(row["seconds"] for row in rows), 3),
        "stops": dict(Counter(row["stop"] for row in rows)),
        **_usage(events, requests),
        "compactions": compactions,
        "summaries": _usage([event for event in events if event.get("kind") == "summary"]),
    }
    if series in ("incident", "replay"):
        report.update(
            ordered=sum(row["ordered"] for row in rows),
            exact=sum(row["exact"] for row in rows),
            first_marker=sum(row["first"] for row in rows),
            last_marker=sum(row["last"] for row in rows),
            both_markers=sum(row["first"] and row["last"] for row in rows),
        )
    if series == "extensions":
        for key in ("skill_loaded", "tool_loaded", "invoked", "contains", "exact"):
            report[key] = sum(row[key] for row in rows) if all(key in row for row in rows) else None
    if series == "replay":
        report.update(
            final_requests=_usage(
                [event for event in events if event.get("kind", "turn") == "turn"]
            ),
            first_marker_in_prompt=sum(row["first_in_prompt"] for row in rows),
            last_marker_in_prompt=sum(row["last_in_prompt"] for row in rows),
        )
    return report


def summarize(path: Path):
    groups = defaultdict(dict)
    catalog = {}
    manifest = None
    series = None
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                if "revision" in row:
                    if index != 1:
                        raise ValueError("unexpected manifest")
                    manifest = row
                    continue
                if "catalog" in row:
                    name = row["catalog"]
                    if name not in {"lazy", "eager"} or name in catalog:
                        raise ValueError("invalid or duplicate catalog mode")
                    if type(row.get("schemas")) is not int or row["schemas"] < 1:
                        raise ValueError("invalid schema count")
                    catalog[name] = {"schemas": row["schemas"], **_usage([row])}
                    continue
                kind = "incident" if "seed" in row else "refactor"
                if row.get("experiment") == "replay" and kind == "incident":
                    kind = "replay"
                if "case" in row:
                    kind = "extensions"
                if series is not None and kind != series:
                    raise ValueError("mixed evidence series")
                series = kind
                identity = row["attempt"] if kind == "refactor" else row["seed"]
                if type(identity) is not int:
                    raise ValueError("invalid numeric identity")
                if kind == "extensions":
                    identity = (identity, row["case"])
                    variant = "after"
                else:
                    variant = row["variant"]
                if variant not in {"before", "after"}:
                    raise ValueError("invalid variant or pairing key")
                if identity in groups[variant]:
                    raise ValueError(f"duplicate {variant} pairing key {identity}")
                if not isinstance(row["stop"], str) or not row["stop"]:
                    raise ValueError("invalid stop reason")
                seconds = row["seconds"]
                if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError("invalid elapsed seconds")
                criteria = (
                    ("passed",) if kind == "refactor" else ("ordered", "first", "last", "exact")
                )
                if kind == "extensions":
                    criteria = ("skill_loaded", "tool_loaded", "invoked", "exact", "passed")
                    if "contains" in row:
                        criteria += ("contains",)
                    if row["passed"] != (
                        row["stop"] == "final" and all(row[k] for k in criteria[:4])
                    ):
                        raise ValueError("inconsistent extension result")
                if kind == "replay":
                    criteria += ("first_in_prompt", "last_in_prompt")
                if any(type(row.get(key)) is not bool for key in criteria):
                    raise ValueError("missing or invalid outcome flags")
                if kind == "refactor" and "checks" in row:
                    success = row["stop"] == "final" and row["checks"] == {
                        "modules": 12,
                        "cases": 840,
                    }
                    if success != row["passed"]:
                        raise ValueError("inconsistent external checks")
                groups[variant][identity] = row
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{index}: {error}") from error
    if not groups:
        raise ValueError(f"{path}: no attempt records")
    paired = len(groups) == 2
    if paired and groups["before"].keys() != groups["after"].keys():
        raise ValueError(f"{path}: before and after have different pairing keys")
    return {
        "file": str(path),
        "series": series,
        "manifest": manifest,
        "paired": paired,
        {"refactor": "attempt_ids", "extensions": "seed_cases"}.get(series, "seed_ids"): sorted(
            next(iter(groups.values()))
        ),
        "catalog": catalog,
        "variants": {
            variant: _variant(group.values(), series) for variant, group in groups.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        paths = {path.resolve() for path in args.paths}
        if len(paths) != len(args.paths):
            raise ValueError("the same input file was supplied more than once")
        reports = [summarize(path) for path in args.paths]
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

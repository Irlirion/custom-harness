"""Run an isolated, read-only catalogue pilot against LM Studio."""

import argparse
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError

from benchmarks.client import DEFAULT_CONFIG, Client, benchmark_config, read_config, validate
from benchmarks.schema import definitions

from .audit import report
from .dataset import generate


def run(task, fixture, settings, client):
    registry = task.registry(fixture, settings)
    tools = definitions(fixture["tools"])
    messages = [
        {"role": "system", "content": fixture["system"].format(missing=fixture["missing"])},
        {"role": "user", "content": task.prompt},
    ]
    steps, seen = [], set()
    for _ in range(settings["max_turns"]):
        start = time.monotonic()
        step = {}
        steps.append(step)
        try:
            response = client(messages, tools)
            choice = response["choices"][0]
            message = choice["message"]
            step.update(usage=response.get("usage"), finish=choice["finish_reason"])
            call = validate(message, step["finish"], seen)
            step["role"] = message["role"]
            if call is None:
                step["content"] = message["content"]
                break
            fn = call["function"]
            reply = registry.execute(fn["name"], fn["arguments"])
            step.update(tool_calls=[call], reply_id=call["id"], reply=reply)
            messages.extend(
                [
                    {"role": "assistant", "content": message.get("content"), "tool_calls": [call]},
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(reply, ensure_ascii=False),
                    },
                ]
            )
        except HTTPError as exc:
            step["failure"] = f"http_{exc.code}"
            break
        except (
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            json.JSONDecodeError,
        ) as exc:
            step["failure"] = type(exc).__name__
            break
        except ValueError as exc:
            step["failure"] = str(exc)
            break
        finally:
            step["seconds"] = round(time.monotonic() - start, 3)
    return {"case": task.case, "block": task.block, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=secrets.randbits(32))
    parser.add_argument("--server-version", required=True)
    args = parser.parse_args()
    config = benchmark_config(args.config)
    settings = config["l1"]
    fixture = read_config(args.config.parent / settings["fixture"])
    client = Client(**config["client"])
    tasks = list(generate(args.seed, fixture, settings))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    header = {
        "seed": args.seed,
        "revision": revision,
        "server_version": args.server_version,
        "model": client.instance(),
        "client": client.settings,
        "settings": settings,
        "fixture": fixture,
    }
    rows = [header]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        print(json.dumps(header, ensure_ascii=False), file=stream, flush=True)
        for task in tasks:
            row = run(task, fixture, settings, client)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            print(task.block, task.case, len(row["steps"]), flush=True)
    return report(rows)


if __name__ == "__main__":
    sys.exit(main())

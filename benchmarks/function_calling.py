"""FC0 transport probe. Expected calls come from the historical test fixture."""

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError

from .client import DEFAULT_CONFIG, Client, validate
from .protocol import accepted, load_protocol
from .schema import definitions, matches


def run_case(case, trial, send, *, concise=False, fixture=None):
    if fixture is None:
        _, fixture, _ = load_protocol()
    spec = fixture["cases"][case]
    tools = definitions({name: fixture["tools"][name] for name in spec["tools"]})
    messages = [
        {"role": "system", "content": fixture["system"]},
        {"role": "user", "content": spec["task"]},
    ]
    steps, seen = [], set()
    result = {
        "variant": "concise" if concise else "original",
        "case": case,
        "trial": trial,
        "ok": False,
        "steps": steps,
    }
    for expected in [*spec["expected"], None]:
        start = time.monotonic()
        step = {}
        steps.append(step)
        try:
            data = send(messages, tools)
            choice = data["choices"][0]
            message = choice["message"]
            step.update(usage=data.get("usage"), finish=choice["finish_reason"])
            call = validate(message, step["finish"], seen)
            if expected is None:
                if call or message["content"].strip() != spec["answer"]:
                    raise ValueError("bad_final")
                result["ok"] = True
                break
            target = fixture["steps"][expected]
            if not call or call["function"]["name"] != target["tool"]:
                raise ValueError("wrong_tool")
            step["tool"] = target["tool"]
            actual = json.loads(call["function"]["arguments"])
            fields = fixture["tools"][target["tool"]]["fields"]
            if not matches(actual, fields) or actual != target.get("args", actual):
                raise ValueError("wrong_arguments")
            reply = target.get("concise", target["reply"]) if concise else target["reply"]
            messages.extend(
                [
                    {"role": "assistant", "content": message.get("content"), "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": call["id"], "content": reply},
                ]
            )
        except HTTPError as exc:
            result["error"] = f"HTTP_{exc.code}"
            break
        except (
            json.JSONDecodeError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OSError,
        ) as exc:
            result["error"] = type(exc).__name__
            break
        except ValueError as exc:
            result["error"] = str(exc)
            break
        finally:
            step["seconds"] = round(time.monotonic() - start, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--concise", action="store_true", help="Use FC0b tool responses")
    args = parser.parse_args()
    settings, fixture, trials = load_protocol(args.config)
    client = Client(**settings)
    if client.expected:
        client.instance()
    rows = []
    for trial in range(1, trials + 1):
        for case in fixture["cases"]:
            row = run_case(case, trial, client, concise=args.concise, fixture=fixture)
            print(json.dumps(row), flush=True)
            rows.append(row)
    return int(not accepted(rows, fixture["cases"], trials))


if __name__ == "__main__":
    sys.exit(main())

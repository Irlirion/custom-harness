"""Measure one native Responses tool round trip with stateless history replay."""

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

from .client import Client, benchmark_config, fetch, read_config
from .schema import schema
from .telemetry import cached


def probe(send, prompt, name, value):
    history = [{"role": "user", "content": prompt}]
    steps = []
    result = {"steps": steps, "call": False, "final": False}
    for turn in range(2):
        start = time.monotonic()
        response = send(history.copy())
        usage = response["usage"]
        steps.append(
            {
                "seconds": round(time.monotonic() - start, 3),
                "input": usage["input_tokens"],
                "output": usage["output_tokens"],
                "cached": cached(usage),
                "status": response["status"],
            }
        )
        if response["status"] != "completed":
            break
        output = response["output"]
        calls = [item for item in output if item["type"] == "function_call"]
        if turn:
            text = "".join(
                part["text"]
                for item in output
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
            result["final"] = not calls and text.strip() == value
            break
        if len(calls) != 1:
            break
        call = calls[0]
        if call["name"] != "lookup" or not call.get("call_id"):
            break
        try:
            if json.loads(call["arguments"]) != {"name": name}:
                break
        except (TypeError, json.JSONDecodeError):
            break
        result["call"] = True
        history.extend(
            [call, {"type": "function_call_output", "call_id": call["call_id"], "output": value}]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = benchmark_config(args.config)
    client = Client(**config["client"])
    instance = client.instance()
    settings = config["responses"]
    long = instance["config"]["context_length"] > settings["short_window"]
    count = settings["long_words" if long else "short_words"]
    name, value = "obj" + secrets.token_hex(3), "V" + str(secrets.randbelow(1000000))
    prompt = settings["prompt"].format(name=name, padding=settings["filler"] * count)
    fixture = read_config(args.config.parent / config["fc0"]["fixture"])
    lookup = fixture["tools"]["lookup"]
    tool = {
        "type": "function",
        "name": "lookup",
        "description": lookup["description"],
        "parameters": schema(lookup["fields"]),
    }

    def send(history):
        body = {
            "input": history,
            "tools": [tool],
            "store": False,
            "model": client.settings["model"],
            "temperature": client.settings["temperature"],
            "max_output_tokens": client.settings["max_tokens"],
        }
        return fetch(client.base + "/v1/responses", client.timeout, body)

    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        result = probe(send, prompt, name, value)
        result["window_check"] = not long or result["steps"][0]["input"] > settings["short_window"]
        result["model"] = instance
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result)
    return int(not (result["final"] and result["window_check"]))


if __name__ == "__main__":
    sys.exit(main())

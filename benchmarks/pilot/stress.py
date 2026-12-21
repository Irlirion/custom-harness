"""Diagnostic only: synthetic observations, two real summary calls and a recall probe."""

import argparse
import json
import secrets
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, Client, benchmark_config, read_config

from .context import Context, size, summary_call
from .tools import Tools


def observation(index, content):
    fn = {"name": "bash", "arguments": json.dumps({"command": f"cat report-{index}.txt"})}
    call = {"id": str(index), "type": "function", "function": fn}
    return [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": content},
    ]


def run(client, config):
    settings = config["improved"]
    stress = config["stress"]
    tools = Tools(config, None)
    skill = next(iter(config["skills"]))
    tools.execute({"name": "load", "arguments": json.dumps({"id": skill})})
    model = client.instance()
    context = Context(
        stress["task"],
        settings,
        model["config"]["context_length"],
        client.settings["max_tokens"],
        tools,
    )
    ticket = f"T{secrets.randbelow(900000) + 100000}"
    events = []
    reports = []
    index = 0
    for _ in range(stress["rounds"]):
        for _ in range(stress["turns_per_round"]):
            text = stress["line"] * stress["lines_per_turn"]
            if index == 0:
                text = f"Validation ticket: {ticket}\n" + text
            turn = observation(index, text)
            context.append(turn, {"prompt_tokens": size(context.messages())}, [{"exit": 0}])
            index += 1
        before = size(context.messages())
        context.compact(lambda msgs: summary_call(client, msgs, settings, events), force=True)
        state = json.loads(context.checkpoint[0]["content"])
        reports.append(
            {
                "estimated_before": before,
                "estimated_after": size(context.messages()),
                "ticket_in_summary": ticket in state["summary"],
                "ticket_in_checkpoint": ticket in context.checkpoint[0]["content"],
                "skill_active": skill in state["active"],
                "task_preserved": context.messages()[1]["content"] == stress["task"],
                "pairs_intact": all(
                    t[0]["tool_calls"][0]["id"] == t[1]["tool_call_id"] for t in context.turns
                ),
            }
        )
    response = client(
        [*context.messages(), {"role": "user", "content": stress["question"]}], tools.visible
    )
    choice = response["choices"][0]
    events.append({"kind": "answer", "usage": response["usage"], "finish": choice["finish_reason"]})
    text = (choice["message"].get("content") or "").strip()
    return {
        "model": model,
        "contains_ticket": ticket in text,
        "answer_chars": len(text),
        "rounds": reports,
        "events": events,
        "exact": choice["finish_reason"] == "stop" and text == ticket,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    client = Client(**benchmark_config(args.config)["client"])
    settings = read_config(DEFAULT_CONFIG.with_name("pilot.toml"))
    with args.output.open("x") as stream:
        result = run(client, settings)
        print(json.dumps(result, indent=2), file=stream)
        print(result)

"""Diagnose chat-template visibility using differences in server-reported input length."""

import json

from harness.tools import Tools

from .common import setup


def main():
    config, model, client = setup()
    tools = Tools(None)
    fixed = [
        {"role": "system", "content": config["agent"]["system"]},
        {"role": "user", "content": "Reply with the exact reference from the earlier work."},
    ]
    call = {
        "id": "probe",
        "type": "function",
        "function": {"name": "bash", "arguments": '{"command":"pwd"}'},
    }
    tail = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "probe", "content": "Exit code: 0\n/task"},
    ]
    ref = "Q47365"
    for role in ("absent", "assistant", "user", "tool_suffix"):
        note = "Earlier work. Reference: " + ref + "\n" + ("context " * 80)
        messages = fixed.copy()
        if role in ("assistant", "user"):
            messages.append({"role": role, "content": note})
        messages.extend(tail)
        if role == "tool_suffix":
            messages[-1] = dict(tail[-1], content=tail[-1]["content"] + "\n" + note)
        response = client(messages, tools.visible, 96)
        choice = response["choices"][0]
        print(
            json.dumps(
                {
                    "profile": model["id"],
                    "placement": role,
                    "usage": response["usage"],
                    "contains": ref in (choice["message"].get("content") or ""),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

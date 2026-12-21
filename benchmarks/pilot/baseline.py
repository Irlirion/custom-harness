"""Original single-tool control, with isolated execution and bounded telemetry."""

import json
from urllib.error import HTTPError


def bash_tool(settings):
    return {
        "type": "function",
        "function": {
            "name": "bash",
            "description": settings["description"],
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": settings["command"]}},
                "required": ["command"],
            },
        },
    }


def baseline(client, box, config, events):
    policy = config["baseline"]
    messages = [
        {"role": "system", "content": policy["system"]},
        {"role": "user", "content": box.task},
    ]
    for _ in range(config["limits"]["turns"]):
        try:
            response = client(messages, [bash_tool(policy)])
        except HTTPError as exc:
            events.append({"http": exc.code})
            return "api_error"
        choice = response["choices"][0]
        msg = choice["message"]
        calls = msg.get("tool_calls") or []
        event = {"usage": response["usage"], "finish": choice["finish_reason"], "calls": []}
        events.append(event)
        if choice["finish_reason"] == "length":
            return "length"
        if not calls:
            return "final" if (msg.get("content") or "").strip() else "empty"
        for call in calls:
            fn = call["function"]
            try:
                args = json.loads(fn["arguments"])
            except json.JSONDecodeError:
                return "bad_json"
            if fn["name"] == "bash" and isinstance(args, dict) and set(args) == {"command"}:
                reply, code = box.bash(args["command"])
            else:
                reply, code = "Error: unknown tool or invalid arguments", "invalid"
            event["calls"].append({"exit": code, "bytes": len(reply.encode())})
            messages.extend(
                [
                    {"role": "assistant", "content": msg.get("content"), "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": call["id"], "content": reply},
                ]
            )
    return "turn_limit"

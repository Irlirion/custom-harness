"""Agent pilot with lazy extensions, bounded retries and complete tool turns."""

import json
from urllib.error import HTTPError

from .context import Context, summary_call
from .tools import Tools


def improved(client, box, config, events):
    settings = config["improved"]
    tools = Tools(config, box)
    window = client.instance()["config"]["context_length"]
    context = Context(box.task, settings, window, client.settings["max_tokens"], tools)
    seen = set()
    previous = None
    repeats = 0

    def summarize(messages):
        return summary_call(client, messages, settings, events)

    for _ in range(config["limits"]["turns"]):
        try:
            compacted = context.compact(summarize)
            try:
                response = client(context.messages(), tools.visible)
            except HTTPError as exc:
                if exc.code != 400 or "context" not in exc.read().decode(errors="replace").lower():
                    raise
                events.append({"http": 400, "kind": "overflow"})
                compacted = context.compact(summarize, force=True)
                response = client(context.messages(), tools.visible)
        except OverflowError:
            return "context_budget_exceeded"
        except HTTPError as exc:
            events.append({"http": exc.code})
            return "api_error"
        choice = response["choices"][0]
        message = choice["message"]
        event = {
            "usage": response["usage"],
            "finish": choice["finish_reason"],
            "calls": [],
            "compacted": compacted,
        }
        events.append(event)
        if choice["finish_reason"] == "length":
            return "length"
        calls = message.get("tool_calls") or []
        if not calls:
            return (
                "final"
                if choice["finish_reason"] == "stop" and (message.get("content") or "").strip()
                else "empty"
            )
        ids = [call.get("id") for call in calls]
        if (
            not all(isinstance(key, str) and key for key in ids)
            or len(set(ids)) != len(ids)
            or seen.intersection(ids)
        ):
            return "invalid_ids"
        seen.update(ids)
        if any(
            not isinstance(call.get("function"), dict)
            or not isinstance(call["function"].get("arguments"), str)
            or not call["function"].get("name")
            for call in calls
        ):
            return "invalid_tool_call"
        signature = json.dumps([call["function"] for call in calls], sort_keys=True)
        repeats = repeats + 1 if previous == signature else 1
        previous = signature
        if repeats > settings["repeat_limit"]:
            return "repeated_call"
        turn = [{"role": "assistant", "content": message.get("content"), "tool_calls": calls}]
        for call in calls:
            fn = call["function"]
            reply, code = tools.execute(fn)
            name = fn["name"] if fn["name"] in ("bash", *config["meta"]) else "unknown"
            event["calls"].append({"name": name, "exit": code, "bytes": len(reply.encode())})
            turn.append({"role": "tool", "tool_call_id": call["id"], "content": reply})
        context.append(turn, response["usage"], event["calls"])
    return "turn_limit"

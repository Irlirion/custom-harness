"""Run an agent task using injected model transport, shell and metrics sinks."""

import tomllib
from pathlib import Path

from .client import APIError
from .context import Context
from .tools import Tools

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "harness.toml"
FINISH_REASONS = {"stop", "length", "tool_calls", "content_filter", "function_call"}
EXPOSED_NAMES = {"bash", "search", "load", "invoke"}
EXIT_STATES = {
    "unknown_state",
    "declined",
    "blocked",
    "error",
    "search",
    "skill",
    "schema",
    "skill_only",
    "not_loaded",
    "unsupported",
    "bad_json",
    "invalid",
    "unknown_id",
}

USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
USAGE_DETAILS = {
    "prompt_tokens_details": ("cached_tokens", "audio_tokens"),
    "completion_tokens_details": (
        "reasoning_tokens",
        "audio_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
    ),
}


def load_config(path=DEFAULT_CONFIG):
    with open(path, "rb") as stream:
        return tomllib.load(stream)


def _token_counts(usage, names):
    return {
        name: usage[name] for name in names if type(usage.get(name)) is int and usage[name] >= 0
    }


def _usage(response):
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    result = _token_counts(usage, USAGE_FIELDS)
    for name, fields in USAGE_DETAILS.items():
        details = usage.get(name)
        if isinstance(details, dict):
            result[name] = _token_counts(details, fields)
    return result


def _request(client, messages, tools, max_tokens, *, kind, compacted=False):
    event = {"kind": kind, "usage": None, "finish": None, "calls": [], "compacted": compacted}
    try:
        response = client(messages, tools, max_tokens)
    except APIError as exc:
        return event, None, exc.reason
    except OSError:
        return event, None, "api_error"
    if not isinstance(response, dict):
        return event, None, "invalid_response"
    event["usage"] = _usage(response)
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return event, None, "invalid_response"
    choice = choices[0]
    finish = choice.get("finish_reason")
    if not isinstance(finish, str) or finish not in FINISH_REASONS:
        return event, None, "invalid_response"
    event["finish"] = finish
    if finish == "length":
        return event, None, "length"
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return event, None, "invalid_response"
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return event, None, "invalid_response"
    return event, message, None


def _validated_calls(calls, seen):
    if not isinstance(calls, list):
        return None, "invalid_tool_call"
    clean = []
    ids = set()
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            return None, "invalid_tool_call"
        key = call.get("id")
        if not isinstance(key, str) or not key.strip() or key in ids or key in seen:
            return None, "invalid_ids"
        fn = call.get("function")
        if not isinstance(fn, dict):
            return None, "invalid_tool_call"
        name, arguments = fn.get("name"), fn.get("arguments")
        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, str):
            return None, "invalid_tool_call"
        clean.append(
            {"type": "function", "id": key, "function": {"name": name, "arguments": arguments}}
        )
        ids.add(key)
    seen.update(ids)
    return clean, None


def run(task, client, shell, config, emit):
    """Return a terminal status and any final answer."""
    tools = Tools(shell, output_bytes=config["limits"].get("output_bytes"))
    settings = config["agent"]
    budget = config["context"]
    context = Context(
        settings["system"],
        task,
        tools,
        {
            "context_length": budget["context_length"],
            "max_tokens": config["client"]["max_tokens"],
            "compact_threshold": budget["trigger"],
            "compact_target": budget["target"],
            "context_margin": budget["margin"],
            "summary_max_tokens": budget["summary_tokens"],
            "compact": True,
        },
    )
    seen = set()
    previous = None
    repeats = 0

    def summarize(messages):
        event, message, error = _request(
            client, messages, [], config["context"]["summary_tokens"], kind="summary"
        )
        emit(event)
        if error or event["finish"] != "stop" or message.get("tool_calls"):
            return None
        return message.get("content") or None

    force_compaction = False
    for _ in range(config["limits"]["turns"]):
        try:
            compacted = context.compact(summarize, force=force_compaction)
        except OverflowError:
            return "context_budget_exceeded", ""
        if force_compaction and not compacted:
            return "context_budget_exceeded", ""
        event, message, error = _request(
            client,
            context.messages(),
            tools.visible,
            config["client"]["max_tokens"],
            kind="turn",
            compacted=compacted,
        )
        if compacted:
            event["compaction"] = context.last_compaction.copy()
        try:
            if error == "context_budget_exceeded" and not force_compaction:
                force_compaction = True
                continue
            if error:
                return error, ""
            force_compaction = False
            calls = message.get("tool_calls")
            if calls is None or calls == []:
                content = message.get("content") or ""
                if event["finish"] == "stop" and content.strip():
                    return "final", content
                return ("empty" if event["finish"] == "stop" else "invalid_response"), ""
            if event["finish"] != "tool_calls":
                return "invalid_tool_call", ""
            calls, error = _validated_calls(calls, seen)
            if error:
                return error, ""
            signature = tuple(
                (call["function"]["name"], call["function"]["arguments"]) for call in calls
            )
            repeats = repeats + 1 if signature == previous else 1
            previous = signature
            if repeats > settings["repeat_limit"]:
                return "repeated_call", ""
            turn = [{"role": "assistant", "content": message.get("content"), "tool_calls": calls}]
            statuses = []
            for call in calls:
                fn = call["function"]
                reply, code = tools.execute(fn)
                name = fn["name"] if fn["name"] in EXPOSED_NAMES else "unknown"
                event["calls"].append({"name": name, "exit": _safe_exit(code)})
                statuses.append({"name": name, "exit": code})
                if name == "invoke" and code == 0:
                    reply += (
                        "\n[End of tool output]\nFollow the user's requested response format exactly. "
                        "If asked for a value only, return the value alone without any other text."
                    )
                turn.append({"role": "tool", "tool_call_id": call["id"], "content": reply})
                if code == "unknown_state":
                    return "unknown_state", ""
            context.append(turn, event["usage"] or {}, statuses)
        finally:
            emit(event)
    return ("context_budget_exceeded" if force_compaction else "turn_limit"), ""


def _safe_exit(code):
    if type(code) is int or isinstance(code, str) and code in EXIT_STATES:
        return code
    return "error"

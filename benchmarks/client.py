"""Shared Chat Completions transport and single-call protocol checks."""

import json
import tomllib
import urllib.request
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "local.toml"


def read_config(path):
    with open(path, "rb") as stream:
        return tomllib.load(stream)


def benchmark_config(path):
    config = read_config(path)
    if "profile" in config:
        profile = config["profile"].copy()
        config = read_config(path.parent / DEFAULT_CONFIG.name)
        config["client"].update(model=profile.pop("model"), expected=profile)
    return config


def fetch(url, timeout, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


class Client:
    def __init__(self, base_url, timeout, expected=None, **settings):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.settings = settings
        self.expected = expected or {}

    def __call__(self, messages, tools):
        payload = dict(self.settings, messages=messages, tools=tools)
        return fetch(self.base + "/v1/chat/completions", self.timeout, payload)

    def instance(self):
        models = fetch(self.base + "/api/v1/models", self.timeout)["models"]
        for model in models:
            for instance in model["loaded_instances"]:
                if instance["id"] == self.settings["model"]:
                    actual = dict(instance, variant=model.get("selected_variant"))
                    for key, value in self.expected.items():
                        observed = actual.get(key, instance["config"].get(key))
                        if observed != value:
                            raise ValueError(f"{key}: expected {value}, got {observed}")
                    return actual
        raise ValueError("model_not_loaded")


def validate(message, finish, seen):
    if message.get("role") != "assistant":
        raise ValueError("wrong_role")
    if message.get("content") is not None and not isinstance(message["content"], str):
        raise ValueError("bad_content")
    calls = message.get("tool_calls", [])
    if not isinstance(calls, list):
        raise ValueError("bad_calls")
    if finish == "length":
        raise ValueError("truncated")
    if not calls and finish == "stop" and (message.get("content") or "").strip():
        return None
    if len(calls) != 1 or finish != "tool_calls":
        raise ValueError("bad_finish")
    call = calls[0]
    key = call.get("id")
    if not isinstance(key, str) or not key.strip() or key in seen:
        raise ValueError("bad_id")
    fn = call.get("function")
    if call.get("type") != "function" or not isinstance(fn, dict):
        raise ValueError("bad_call")
    if not isinstance(fn.get("name"), str) or not fn["name"].strip():
        raise ValueError("bad_name")
    if not isinstance(fn.get("arguments"), str):
        raise ValueError("bad_arguments")
    seen.add(key)
    return call

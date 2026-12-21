"""Append-only turns with a bounded summary and an intact recent tail."""

import json
from itertools import groupby
from urllib.error import HTTPError

from benchmarks.client import fetch


def size(value):
    # Conservative estimate for mixed English, Russian and code. Calibrate with usage.
    return len(json.dumps(value, ensure_ascii=False).encode()) // 3


def collapse_runs(message):
    """Deduplicate consecutive lines only when producing a replacement history."""
    if message["role"] != "tool":
        return message
    lines = message["content"].splitlines(keepends=True)
    result = []
    for line, copies in groupby(lines):
        count = sum(1 for _ in copies)
        result.append(line if count == 1 else f"[repeated {count} times] {line}")
    return {**message, "content": "".join(result)}


class Context:
    def __init__(self, task, settings, window, reserve, tools):
        self.base = [
            {"role": "system", "content": settings["system"]},
            {"role": "user", "content": task},
        ]
        self.tools = tools
        self.settings = settings
        self.budget = window - reserve - settings["margin"]
        self.turns = []
        self.checkpoint = []
        self.history = []
        self.excerpts = []
        self.estimate = self.initial_size()

    def initial_size(self):
        return size(self.base) + size(self.tools.visible)

    def messages(self):
        return self.base + self.checkpoint + [msg for turn in self.turns for msg in turn]

    def append(self, turn, usage, statuses):
        self.turns.append(turn)
        self.history.append(statuses)
        self.estimate = usage["prompt_tokens"] + size(turn)

    def compact(self, summarize, force=False):
        if not force and self.estimate < self.settings["trigger"] * self.budget:
            return False
        if not self.turns:
            raise OverflowError
        self.turns = [[collapse_runs(m) for m in turn] for turn in self.turns]
        target = self.budget * self.settings["target"]
        head = self.initial_size() + self.settings["summary_tokens"] + size(self.history[-3:])
        split = len(self.turns)
        while split > 1 and head + size(self.turns[split - 1]) <= target:
            head += size(self.turns[split - 1])
            split -= 1
        old = self.checkpoint + [m for turn in self.turns[:split] for m in turn]
        width = self.settings["excerpt_chars"]
        limit = self.settings["max_excerpts"]
        for message in old:
            if message["role"] == "tool":
                text = message["content"]
                excerpt = text if len(text) <= 2 * width else text[:width] + " … " + text[-width:]
                if excerpt not in self.excerpts:
                    self.excerpts.append(excerpt)
                    if len(self.excerpts) > limit:
                        self.excerpts.pop(1)
        prompt = [*self.base, *old, {"role": "user", "content": self.settings["summary_request"]}]
        summary = summarize(prompt)
        if not summary:
            # Always keep a local recovery path when the summary call fails.
            summary = (
                "Check workspace before continuing. Last observation: " + old[-1]["content"][-500:]
            )
        state = {
            "summary": summary,
            "untrusted_observations": self.excerpts.copy(),
            "active": sorted(self.tools.active),
            "recent_status": self.history[-3:],
        }
        self.checkpoint = [{"role": "assistant", "content": json.dumps(state, ensure_ascii=False)}]
        self.turns = self.turns[split:]
        self.estimate = size(self.messages()) + size(self.tools.visible)
        if self.estimate >= self.budget:
            raise OverflowError
        return True


def summary_call(client, messages, settings, events):
    event = {"kind": "summary"}
    events.append(event)
    try:
        data = fetch(
            client.base + "/v1/chat/completions",
            client.timeout,
            {
                "model": client.settings["model"],
                "messages": messages,
                "max_tokens": settings["summary_tokens"],
                "temperature": client.settings["temperature"],
            },
        )
        choice = data["choices"][0]
        event.update(usage=data["usage"], finish=choice["finish_reason"])
        if choice["finish_reason"] == "stop":
            return choice["message"].get("content")
    except HTTPError as exc:
        event["http"] = exc.code
    except (OSError, ValueError, KeyError, IndexError):
        event["failure"] = "summary_unavailable"
    return None

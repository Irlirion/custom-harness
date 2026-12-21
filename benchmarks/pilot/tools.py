"""Registry for trusted local extensions. All executable actions stay in the sandbox."""

import json
import re
import shlex

from benchmarks.schema import definitions, matches, schema

from .baseline import bash_tool


class Tools:
    def __init__(self, config, box):
        self.box = box
        self.visible = [bash_tool(config["baseline"]), *definitions(config["meta"])]
        self.config = config
        self.entries = config["skills"] | config["functions"]
        self.active = set()
        self.blocked = set()

    def search(self, query):
        tokens = set(re.findall(r"\w+", query.lower()))
        hits = []
        for key, entry in self.entries.items():
            terms = set(re.findall(r"\w+", entry["description"].lower())) | {key}
            score = len(tokens & terms)
            if score:
                hits.append((-score, key))
        return [
            {
                "id": key,
                "kind": "skill" if key in self.config["skills"] else "function",
                "description": self.entries[key]["description"],
            }
            for _, key in sorted(hits)[: self.config["improved"]["search_limit"]]
        ]

    def shell(self, command):
        if command in self.blocked:
            return "Previous outcome unknown. Inspect state instead of repeating.", "blocked"
        result, code = self.box.bash(command)
        if code == "unknown_state":
            self.blocked.add(command)
        return result, code

    def execute(self, fn):
        name = fn["name"]
        try:
            args = json.loads(fn["arguments"])
        except (json.JSONDecodeError, TypeError):
            return "Expected valid JSON arguments", "bad_json"
        if name == "bash":
            if not matches(args, {"command": "string"}):
                return "Expected command string", "invalid"
            return self.shell(args["command"])
        spec = self.config["meta"].get(name)
        if not spec or not matches(args, spec["fields"]):
            return "Invalid call. Check visible tool names and required fields.", "invalid"
        if name == "search":
            return json.dumps(self.search(args["query"]), ensure_ascii=False), "search"
        key = args["id"]
        entry = self.entries.get(key)
        if not entry:
            return "Unknown id. Call search first.", "unknown_id"
        if name == "load":
            self.active.add(key)
            if "instructions" in entry:
                return entry["instructions"], "skill"
            return json.dumps(schema({entry["field"]: "string"})), "schema"
        if key not in self.active or key not in self.config["functions"]:
            return "Load the function first. Skills are instructions.", "not_loaded"
        field = entry["field"]
        if not matches(args["args"], {field: "string"}):
            return f"Expected a string field named {field}", "invalid"
        return self.shell(entry["prefix"] + " " + shlex.quote(args["args"][field]))

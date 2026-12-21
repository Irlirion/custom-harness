"""Read-only synthetic functions. No knowledge of the target or expected call order."""
import json
import re
from dataclasses import dataclass


def schema(fields):
    return dict(type="object", required=list(fields), additionalProperties=False,
                properties={name: {"type": kind} for name, kind in fields.items()})


def definitions(tools):
    return [dict(type="function", function=dict(name=name, description=spec["description"],
                                                parameters=schema(spec["fields"])))
            for name, spec in tools.items()]


def matches(args, fields):
    types = {"string": str, "object": dict}
    return (isinstance(args, dict) and args.keys() == fields.keys()
            and all(isinstance(args[k], types[t]) and args[k] for k, t in fields.items()))


@dataclass(frozen=True)
class Entry:
    id: str
    domain: str
    field: str
    value: str

    def summary(self):
        return {"id": self.id, "description": f"{self.domain} {self.field}"}


class Registry:
    def __init__(self, entries, record, scope, fixture, top_k):
        self.entries = {entry.id: entry for entry in entries}
        self.record = record
        self.scope = scope
        self.fixture = fixture
        self.limit = top_k
        self.active = set()

    def search(self, query):
        tokens = set(re.findall(r"\w+", query.casefold()))
        ranked = []
        for entry in self.entries.values():
            score = len(tokens.intersection((entry.domain, entry.field)))
            if score:
                ranked.append((-score, entry.id, entry))
        return {"matches": [e.summary() for _, _, e in sorted(ranked)[:self.limit]]}

    def execute(self, name, arguments):
        spec = self.fixture["tools"].get(name)
        if not spec:
            return {"error": "unknown_tool"}
        try:
            args = json.loads(arguments)
        except json.JSONDecodeError:
            return {"error": "invalid_json"}
        if not matches(args, spec["fields"]):
            return {"error": "invalid_fields", "expected": spec["fields"]}
        if name == "search":
            return self.search(args["query"])
        entry = self.entries.get(args["id"])
        if not entry:
            return {"error": "unknown_id"}
        fields = {"name": "string"}
        if name == "load":
            self.active.add(entry.id)
            return dict(entry.summary(), parameters=schema(fields))
        if entry.id not in self.active:
            return {"error": "load_required"}
        if not matches(args["args"], fields):
            return {"error": "invalid_args", "expected": fields}
        key = args["args"]["name"]
        if self.scope and key == self.record:
            return {"error": "scope_required",
                    "hint": self.fixture["scope_error"].format(scope=self.scope)}
        expected = f"{self.scope}/{self.record}" if self.scope else self.record
        if key != expected:
            return {"error": "unknown_record"}
        return {"value": entry.value}

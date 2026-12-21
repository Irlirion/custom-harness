"""A trusted extension catalogue with lazy discovery and sandbox execution."""

import json
import re
import shlex
import tomllib
from collections.abc import Callable
from pathlib import Path, PurePosixPath

type Result = tuple[str, int | str]

CATALOG = Path(__file__).resolve().parents[1] / "configs" / "extensions.toml"
SEARCH_LIMIT = 5


def _schema(name: str, description: str, fields: dict[str, str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": detail} for key, detail in fields.items()
                },
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


def _words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


def _search_score(query: set[str], terms: set[str]) -> int:
    score = 0
    for word in query:
        if word in terms:
            score += 3
        elif len(word) >= 4 and any(
            term.startswith(word) or (len(term) >= 4 and word.startswith(term)) for term in terms
        ):
            score += 1
    return score


class Tools:
    def __init__(self, shell: Callable[[str], Result], *, output_bytes: int | None = None):
        with CATALOG.open("rb") as stream:
            catalog = tomllib.load(stream)
        self._skills = catalog["skills"]
        self._tools = catalog["tools"]
        if self._skills.keys() & self._tools.keys():
            raise ValueError("Skill and tool IDs must be unique")
        self._entries = self._skills | self._tools
        self._terms = {
            key: _words(f"{key} {entry['keywords']} {entry['description']}")
            for key, entry in self._entries.items()
        }
        for entry in self._tools.values():
            if entry.get("byte_limit"):
                size = str(min(output_bytes or entry["byte_limit"], entry["byte_limit"]))
                entry["argv"] = [arg.replace("{bytes}", size) for arg in entry["argv"]]
                entry["argument"] = entry["argument"].replace("{bytes}", size)
        self._shell = shell
        self._unknown_commands: set[str] = set()
        self.active: set[str] = set()
        self.visible = [
            _schema("bash", "Run a shell command in the project.", {"command": "Shell command"}),
            _schema(
                "search",
                "Find tools and skills by keyword.",
                {"query": "Short search keywords in English or Russian"},
            ),
            _schema(
                "load",
                "Load a tool for invoke, or read a skill and follow its instructions.",
                {"id": "Exact ID from search"},
            ),
            _schema(
                "invoke",
                "Run a loaded tool. Pass its argument directly as the value string.",
                {"id": "Loaded tool ID", "value": "String argument from load"},
            ),
        ]

    @property
    def skill_instructions(self) -> dict[str, str]:
        return {key: entry["instructions"] for key, entry in self._skills.items()}

    def _search(self, query: str) -> Result:
        words = _words(query)
        hits = []
        for key, terms in self._terms.items():
            score = _search_score(words, terms)
            if score:
                if query.strip().casefold() == key:
                    score += 100
                hits.append((-score, key))
        result = [
            {
                "id": key,
                "kind": "skill" if key in self._skills else "tool",
                "description": self._entries[key]["description"],
            }
            for _, key in sorted(hits)[:SEARCH_LIMIT]
        ]
        return json.dumps(result, ensure_ascii=False, separators=(",", ":")), "search"

    def _run(self, command: str) -> Result:
        if command in self._unknown_commands:
            return "Previous outcome unknown. Inspect project state before proceeding.", "blocked"
        result, status = self._shell(command)
        if status == "unknown_state":
            self._unknown_commands.add(command)
        return result, status

    def _load(self, key: str) -> Result:
        entry = self._entries[key]
        self.active.add(key)
        if key in self._skills:
            return f"Skill {key}. Follow these instructions:\n{entry['instructions']}", "skill"
        contract = (
            f"Tool {key}. {entry['argument']} "
            f"Use invoke with id={key} and value taken from the task. "
            "Follow the user's output format exactly. If only a value was requested, omit all commentary."
        )
        return contract, "schema"

    def _skill_feedback(self, key: str) -> Result:
        if key not in self.active:
            return f"{key} is a skill. Call load and follow its instructions.", "skill_only"
        available = sorted(self.active & self._tools.keys())
        hint = " Executable IDs for invoke: " + ", ".join(available) if available else ""
        return (
            f"{key} is already loaded. It is guidance only. Use bash to perform the next step.{hint}",
            "skill_only",
        )

    def _invoke(self, key: str, value: str) -> Result:
        if key in self._skills:
            return self._skill_feedback(key)
        if key not in self.active:
            return f"Call load with id {key} before invoke.", "not_loaded"
        entry = self._tools[key]
        if entry["field"] == "code" and value.lstrip().startswith("```"):
            return "Pass raw Python code as value without Markdown fences.", "invalid"
        if entry["field"] == "path":
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
                return "Use a file path relative to the project directory.", "invalid"
            value = f"./{path}"
        return self._run(shlex.join([*entry["argv"], value]))

    def _extension_arguments(self, args: dict) -> dict:
        nested = args.get("args")
        if (
            args.keys() <= {"id", "args"}
            and isinstance(nested, dict)
            and not ("id" in args and "id" in nested)
        ):
            args = nested if "id" not in args else {**nested, "id": args["id"]}
        key = args.get("id")
        if isinstance(key, str) and key in self._tools:
            field = self._tools[key]["field"]
            if args.keys() == {"id", field}:
                args = {"id": key, "value": args[field]}
        return args

    def execute(self, fn: dict) -> Result:
        name = fn.get("name")
        if name not in ("bash", "search", "load", "invoke"):
            if isinstance(name, str) and name in self._entries:
                action = "follow the instructions" if name in self._skills else "use invoke"
                return f"Call load with id {name}, then {action}.", "unsupported"
            return "Choose one of bash, search, load, or invoke.", "unsupported"
        try:
            args = json.loads(fn.get("arguments"))
        except (ValueError, TypeError, RecursionError):
            return "Pass a valid JSON object as arguments.", "bad_json"
        if not isinstance(args, dict):
            return "Pass a JSON object as arguments.", "invalid"

        if name in ("load", "invoke"):
            args = self._extension_arguments(args)
        if name == "invoke" and args.keys() == {"id"}:
            key = args["id"]
            if isinstance(key, str) and key in self._skills:
                return self._skill_feedback(key)
        expected = {
            "bash": ("command",),
            "search": ("query",),
            "load": ("id",),
            "invoke": ("id", "value"),
        }[name]
        if args.keys() != set(expected) or any(
            not isinstance(args[key], str)
            or not args[key].strip()
            or re.search(r"[\x00\ud800-\udfff]", args[key])
            for key in expected
        ):
            return (
                f"Pass only these nonempty string fields to {name}: {', '.join(expected)}.",
                "invalid",
            )

        if name == "bash":
            return self._run(args["command"])
        if name == "search":
            return self._search(args["query"])
        key = args["id"]
        if key not in self._entries:
            return "Unknown id. Call search and use an exact ID from the results.", "unknown_id"
        if name == "load":
            return self._load(key)
        return self._invoke(key, args["value"])

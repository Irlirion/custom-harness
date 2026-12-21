"""External behavioral checks. Run candidate code only inside the evaluation sandbox."""

import argparse
import importlib
import itertools
import json
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch


def cases(key, legacy, default):
    # Independently enumerate which keys are present in each of the three sources.
    for states in itertools.product(range(4), repeat=3):
        sources = []
        values = []
        for i, mask in enumerate(states):
            source = {"unrelated": "ignored"}
            for bit, field in enumerate((key, legacy)):
                if mask & (1 << bit):
                    source[field] = f"{i}-{bit}"
                    values.append(source[field])
            sources.append(source)
        yield sources, values[0] if values else default
    for field in (key, legacy):
        for index in range(3):
            sources = [{} for _ in range(3)]
            sources[index][field] = ""
            if index < 2:
                sources[index + 1][key] = "fallback"
            yield sources, ""


def verify(root, modules):
    sys.path.insert(0, str(root.resolve()))
    shared = importlib.import_module("shared")
    examples = json.loads((root / "examples.json").read_text())
    if set(examples) != set(modules):
        raise ValueError("wrong example modules")
    checked = 0
    for name, (key, legacy, default) in modules.items():
        module = importlib.import_module(name)
        if (key, legacy, default) != (module.KEY, module.LEGACY, module.DEFAULT):
            raise ValueError(f"{name}: constants changed")
        if examples[name] != {key: default}:
            raise ValueError(f"{name}: wrong example")
        marker = object()
        with patch.object(shared, "resolve", return_value=marker) as resolve:
            if module.read({}, {}, {}) is not marker:
                raise ValueError(f"{name}: missing delegation")
            resolve.assert_called_once()
        for sources, expected in cases(key, legacy, default):
            provided = [dict(source) for source in sources]
            actual = module.read(*provided)
            if actual != expected or provided != sources:
                raise ValueError(f"{name}: {sources!r} expected {expected!r}, got {actual!r}")
            checked += 1
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        modules = tomllib.load(stream)["modules"]
    print(json.dumps({"modules": len(modules), "cases": verify(args.root, modules)}))

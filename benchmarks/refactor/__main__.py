"""Generate a fresh workspace with only the task and its starting files."""

import argparse
import json
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, read_config

MODULE = """KEY = {key!r}
LEGACY = {legacy!r}
DEFAULT = {default!r}


def read(cli, env, file):
    return cli.get(LEGACY) or file.get(KEY) or env.get(KEY) or DEFAULT
"""


def create(root, modules):
    root.mkdir(exist_ok=False, parents=True)
    examples = {}
    for name, (key, legacy, default) in modules.items():
        if not name.isidentifier():
            raise ValueError("Invalid module name")
        source = MODULE.format(key=key, legacy=legacy, default=default)
        (root / f"{name}.py").write_text(source)
        examples[name] = {legacy: default}
    (root / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    (root / "TASK.md").write_text(Path(__file__).with_name("task.md").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG.with_name("refactor.toml"))
    args = parser.parse_args()
    create(args.root, read_config(args.config)["modules"])

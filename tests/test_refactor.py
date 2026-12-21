import json
import subprocess
import sys

import pytest

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.refactor import verify
from benchmarks.refactor.__main__ import create

REFERENCE = """def resolve(cli, env, file, key, legacy, default):
    for source in (cli, env, file):
        for field in (key, legacy):
            if field in source:
                return source[field]
    return default
"""


CONFIG = DEFAULT_CONFIG.with_name("refactor.toml")


@pytest.fixture
def modules():
    return read_config(CONFIG)["modules"]


@pytest.fixture
def root(tmp_path, modules):
    path = tmp_path / "candidate"
    create(path, modules)
    return path


def verify_candidate(root):
    return subprocess.run(
        [sys.executable, "-IB", verify.__file__, root, CONFIG],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def solve(modules, root):
    examples = {}
    for name, (key, _, default) in modules.items():
        path = root / f"{name}.py"
        constants = path.read_text().split("def read")[0]
        path.write_text(
            "import shared\n" + constants + "def read(cli, env, file):\n"
            "    return shared.resolve(cli, env, file, KEY, LEGACY, DEFAULT)\n"
        )
        examples[name] = {key: default}
    (root / "examples.json").write_text(json.dumps(examples))
    (root / "shared.py").write_text(REFERENCE)


def test_initial_and_reference(root, modules):
    assert verify_candidate(root).returncode != 0
    solve(modules, root)
    result = verify_candidate(root)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"modules": 12, "cases": 840}


def test_empty_string_regression(root, modules):
    solve(modules, root)
    (root / "shared.py").write_text(REFERENCE.replace("field in source", "source.get(field)"))
    result = verify_candidate(root)
    assert result.returncode != 0
    assert "expected ''" in result.stderr


def test_reversed_priority(root, modules):
    solve(modules, root)
    (root / "shared.py").write_text(REFERENCE.replace("(cli, env, file)", "(file, env, cli)"))
    assert verify_candidate(root).returncode != 0


def test_stale_examples(root, modules):
    solve(modules, root)
    (root / "examples.json").write_text("{}")
    assert verify_candidate(root).returncode != 0

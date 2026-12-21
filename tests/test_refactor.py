import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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


class FixtureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "candidate"
        self.config = DEFAULT_CONFIG.with_name("refactor.toml")
        self.modules = read_config(self.config)["modules"]
        create(self.root, self.modules)

    def verify_candidate(self):
        return subprocess.run(
            [sys.executable, "-IB", verify.__file__, self.root, self.config],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def solve(self):
        examples = {}
        for name, (key, _, default) in self.modules.items():
            path = self.root / f"{name}.py"
            constants = path.read_text().split("def read")[0]
            path.write_text(
                "import shared\n" + constants + "def read(cli, env, file):\n"
                "    return shared.resolve(cli, env, file, KEY, LEGACY, DEFAULT)\n"
            )
            examples[name] = {key: default}
        (self.root / "examples.json").write_text(json.dumps(examples))
        (self.root / "shared.py").write_text(REFERENCE)

    def test_initial_and_reference(self):
        self.assertNotEqual(self.verify_candidate().returncode, 0)
        self.solve()
        result = self.verify_candidate()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"modules": 12, "cases": 840})

    def test_empty_string_regression(self):
        self.solve()
        (self.root / "shared.py").write_text(
            REFERENCE.replace("field in source", "source.get(field)")
        )
        result = self.verify_candidate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expected ''", result.stderr)

    def test_reversed_priority(self):
        self.solve()
        (self.root / "shared.py").write_text(
            REFERENCE.replace("(cli, env, file)", "(file, env, cli)")
        )
        self.assertNotEqual(self.verify_candidate().returncode, 0)

    def test_stale_examples(self):
        self.solve()
        (self.root / "examples.json").write_text("{}")
        self.assertNotEqual(self.verify_candidate().returncode, 0)

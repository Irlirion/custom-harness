"""One private Docker volume per task. Never execute candidate code on the host."""

import json
import subprocess
import tempfile
import uuid
from pathlib import Path

from benchmarks.client import DEFAULT_CONFIG, read_config
from benchmarks.refactor import verify
from benchmarks.refactor.__main__ import create

SEED = """import json, pathlib, sys
for name, text in json.load(sys.stdin).items():
    pathlib.Path(name).write_text(text)
"""
WRAPPER = """
ulimit -f 8192
timeout -k 1 "$1" /bin/bash -c "$2" >/tmp/output 2>&1
rc=$?
head -c "$3" /tmp/output
if [ "$(wc -c </tmp/output)" -gt "$3" ]; then echo '[truncated]'; fi
exit "$rc"
"""


def classify_error(error):
    """Retain a reason code only. Never copy candidate output into the report."""
    last = error.strip().splitlines()[-1] if error.strip() else ""
    kind = last.partition(":")[0]
    categories = {
        "wrong example modules": "example_set",
        "wrong example": "example_value",
        "constants changed": "constants",
        "missing delegation": "delegation",
        "expected ": "behavior",
        "No module named 'shared'": "missing_shared",
    }
    reason = next((name for phrase, name in categories.items() if phrase in last), "other")
    return {"error": kind if kind.isidentifier() else "invalid_output", "category": reason}


class Sandbox:
    def __init__(self, config):
        settings = config["sandbox"]
        self.limits = config["limits"]
        self.docker = ["docker", "--context", settings["context"]]
        self.volume = "harness-" + uuid.uuid4().hex
        self.image = settings["image"]
        self.flags = [
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit",
            str(settings["pids"]),
            "--memory",
            settings["memory"],
            "--cpus",
            str(settings["cpus"]),
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=32m",
            "--workdir",
            "/task",
        ]
        self.config = DEFAULT_CONFIG.with_name("refactor.toml")

    def docker_call(self, args, data=None, check=True):
        return subprocess.run(
            self.docker + args,
            input=data,
            capture_output=True,
            timeout=self.limits["command_seconds"] + 20,
            check=check,
        )

    def run(self, args, *, data=None, evaluation=False, check=True):
        mode = "ro" if evaluation else "rw"
        mounts = ["-v", f"{self.volume}:/task:{mode}"]
        if evaluation:
            mounts += [
                "-v",
                f"{verify.__file__}:/verify.py:ro",
                "-v",
                f"{self.config}:/config.toml:ro",
            ]
        return self.docker_call(
            ["run", "--rm", "-i", "--pull=never", *self.flags, *mounts, self.image, *args],
            data=data,
            check=check,
        )

    def __enter__(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture"
            create(root, read_config(self.config)["modules"])
            files = {path.name: path.read_text() for path in root.iterdir()}
        self.task = files["TASK.md"]
        self.docker_call(["volume", "create", self.volume])
        try:
            self.run(["python", "-IB", "-c", SEED], data=json.dumps(files).encode())
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        self.docker_call(["volume", "rm", self.volume])

    def __exit__(self, *_):
        self.close()

    def bash(self, command):
        if not isinstance(command, str) or not command.strip() or "\0" in command:
            return "invalid command", "invalid_command"
        result = self.run(
            [
                "/bin/bash",
                "-c",
                WRAPPER,
                "runner",
                str(self.limits["command_seconds"]),
                command,
                str(self.limits["output_bytes"]),
            ],
            check=False,
        )
        if result.returncode == 125 and result.stderr:
            raise RuntimeError("Docker failed to start command")
        if result.returncode in (124, 137):
            return "Timeout or process killed. Check state before retrying.", "unknown_state"
        text = result.stdout.decode(errors="replace")
        return f"Exit code: {result.returncode}\n{text}", result.returncode

    def evaluate(self):
        result = self.run(
            ["python", "-IB", "/verify.py", "/task", "/config.toml"], evaluation=True, check=False
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
        error = result.stderr.decode(errors="replace")
        if result.returncode == 125 or "/verify.py" not in error:
            raise RuntimeError("verifier infrastructure failed")
        return classify_error(error)

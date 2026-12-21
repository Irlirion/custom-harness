"""Interactive shell approval and entry point for the coding harness."""

import argparse
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from .client import Client
from .runtime import DEFAULT_CONFIG, load_config, run

ENVIRONMENT = {"PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TMP", "TEMP"}


class LocalShell:
    def __init__(self, cwd, timeout, output_bytes, *, assume_yes=False):
        self.cwd = cwd
        self.timeout = timeout
        self.output_bytes = output_bytes
        self.assume_yes = assume_yes
        self.environment = {name: os.environ[name] for name in ENVIRONMENT if name in os.environ}

    def __call__(self, command):
        if not self.assume_yes:
            print(
                f"Run in {str(self.cwd)!r}?\n{json.dumps(command)} [y/N] ", end="", file=sys.stderr
            )
            sys.stderr.flush()
            try:
                allowed = input().strip().casefold() in {"y", "yes"}
            except EOFError:
                allowed = False
            if not allowed:
                return "User declined. The command was not run.", "declined"

        try:
            process = subprocess.Popen(
                ["bash", "--noprofile", "--norc", "-c", command],
                cwd=self.cwd,
                env=self.environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except (OSError, ValueError):
            return "Could not start bash.", 126

        output = bytearray()
        truncated = False
        deadline = time.monotonic() + self.timeout
        with process:
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = max(0, deadline - time.monotonic())
                        if not remaining or not selector.select(remaining):
                            raise TimeoutError
                        data = os.read(process.stdout.fileno(), 8192)
                        if not data:
                            break
                        room = self.output_bytes - len(output)
                        output.extend(data[:room])
                        truncated = truncated or len(data) > room
                code = process.wait(timeout=max(0, deadline - time.monotonic()))
            except (TimeoutError, subprocess.TimeoutExpired, OSError):
                return "Command interrupted. Its side effects are unknown.", "unknown_state"
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
        reply = output.decode("utf-8", errors="replace")
        if truncated:
            reply += "\n[Output truncated.]"
        return reply, code


def _validate(config):
    client, limits, agent, context = (
        config["client"],
        config["limits"],
        config["agent"],
        config["context"],
    )
    for table, field in (
        (client, "max_tokens"),
        (limits, "turns"),
        (limits, "output_bytes"),
        (agent, "repeat_limit"),
        (context, "context_length"),
        (context, "summary_tokens"),
    ):
        if type(table[field]) is not int or table[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    for table, field in ((client, "timeout"), (limits, "command_seconds")):
        if not math.isfinite(table[field]) or table[field] <= 0:
            raise ValueError(f"{field} must be finite and positive")
    if type(context["margin"]) is not int or context["margin"] < 0:
        raise ValueError("margin must be a nonnegative integer")
    if not 0 < context["target"] < context["trigger"] <= 1:
        raise ValueError("Expected 0 < target < trigger <= 1")
    if context["context_length"] <= client["max_tokens"] + context["margin"]:
        raise ValueError("Context length cannot accommodate the response reserve and margin")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a coding task with a Chat Completions model.")
    parser.add_argument("task", help="Task for the agent")
    parser.add_argument(
        "--cwd", type=Path, default=Path.cwd(), help="Working directory for commands"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to harness TOML")
    parser.add_argument("--base-url", help="Model server base URL")
    parser.add_argument("--model", help="Model identifier")
    parser.add_argument(
        "--yes", action="store_true", help="Run commands without approval in a trusted environment"
    )
    args = parser.parse_args(argv)
    if not args.task.strip():
        parser.error("task must contain text")

    if not args.cwd.is_dir():
        parser.error("working directory does not exist")
    try:
        config = load_config(args.config)
        settings = config["client"]
        settings["base_url"] = (
            args.base_url or os.getenv("HARNESS_BASE_URL") or settings["base_url"]
        )
        settings["model"] = args.model or os.getenv("HARNESS_MODEL") or settings["model"]
        if "HARNESS_CONTEXT_LENGTH" in os.environ:
            config["context"]["context_length"] = int(os.environ["HARNESS_CONTEXT_LENGTH"])
        _validate(config)
        api_key = os.getenv("HARNESS_API_KEY") or os.getenv("LM_STUDIO_API_KEY")
        client = Client(settings, api_key)
        limits = config["limits"]
        shell = LocalShell(
            args.cwd.resolve(),
            limits["command_seconds"],
            limits["output_bytes"],
            assume_yes=args.yes,
        )
    except (OSError, KeyError, TypeError, ValueError):
        print("Invalid harness configuration. Check the TOML and overrides.", file=sys.stderr)
        return 2

    def execute(command):
        output, code = shell(command)
        if isinstance(code, int):
            return f"Exit code: {code}\n{output}", code
        return output, code

    try:
        status, answer = run(args.task, client, execute, config, emit=lambda event: None)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    if status != "final":
        print(f"Harness stopped ({status}).", file=sys.stderr)
        return 1
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

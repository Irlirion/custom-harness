"""Configuration and acceptance rules for the historical FC0 probe."""

from .client import DEFAULT_CONFIG, benchmark_config, read_config


def load_protocol(path=DEFAULT_CONFIG):
    config = benchmark_config(path)
    settings = config["fc0"]
    fixture = read_config(path.parent / settings["fixture"])
    return config["client"], fixture, settings["trials"]


def accepted(rows, cases, trials):
    expected = {(name, trial) for name in cases for trial in range(1, trials + 1)}
    if len(rows) != len(expected) or {(r["case"], r["trial"]) for r in rows} != expected:
        raise ValueError("Incomplete series")
    if len({r.get("variant", "original") for r in rows}) != 1:
        raise ValueError("Mixed variants")
    return all(
        sum(row["ok"] for row in rows if row["case"] == name) >= case["minimum"]
        for name, case in cases.items()
    )

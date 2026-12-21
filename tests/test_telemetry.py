import pytest

from benchmarks.telemetry import cached, phase, summarize


def test_missing_is_unknown():
    assert cached({"input_tokens": 10}) is None
    with pytest.raises(ValueError, match="invalid cached token count"):
        cached({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 11}})


def test_progress_is_not_end():
    events = [
        (1, {"type": "prompt_processing.start"}),
        (3, {"type": "prompt_processing.progress", "progress": 0.9}),
        (4, {"type": "chat.end", "result": {"stats": {"input_tokens": 100}}}),
    ]
    data = phase(events)
    assert data["prefill_seconds"] is None
    assert data["progress_rate"] == 45


def test_unmatched_inputs():
    group = {name: {"input": 100, "cached": 0} for name in ("prime", "repeat", "control")}
    group["repeat"]["cached"] = 80
    assert summarize([group])["wins"] == 1
    group["control"]["input"] = 99
    with pytest.raises(ValueError, match="input lengths differ"):
        summarize([group])


def test_published_measurements():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "specs/001-agent/data/cache.json"
    evidence = json.loads(path.read_text())
    settings = evidence["settings"]
    assert len(evidence["phases"]) == settings["blocks"]
    for length in settings["lengths"]:
        groups = evidence["groups"][str(length)]
        assert len(groups) == settings["blocks"]
        assert summarize(groups)["wins"] >= settings["min_wins"]

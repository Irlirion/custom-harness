import pytest

from benchmarks.protocol import load_protocol
from benchmarks.report import summarize


def test_gate():
    rows = [
        {"case": c, "trial": i, "ok": True, "steps": []}
        for c in load_protocol()[1]["cases"]
        for i in range(1, 4)
    ]
    with pytest.raises(ValueError, match="Incomplete series"):
        summarize(rows[:-1])
    rows[3].update(ok=False, error="wrong_arguments")
    assert summarize(rows)
    rows[0].update(ok=False, error="bad_final")
    assert not summarize(rows)

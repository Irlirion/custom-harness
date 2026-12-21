import contextlib
import io
import unittest

from benchmarks.protocol import load_protocol
from benchmarks.report import summarize


class ReportTests(unittest.TestCase):
    def test_gate(self):
        rows = [
            {"case": c, "trial": i, "ok": True, "steps": []}
            for c in load_protocol()[1]["cases"]
            for i in range(1, 4)
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                summarize(rows[:-1])
            rows[3].update(ok=False, error="wrong_arguments")
            self.assertTrue(summarize(rows))
            rows[0].update(ok=False, error="bad_final")
            self.assertFalse(summarize(rows))

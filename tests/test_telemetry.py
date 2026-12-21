import unittest

from benchmarks.telemetry import cached, phase, summarize


class TelemetryTests(unittest.TestCase):
    def test_missing_is_unknown(self):
        self.assertIsNone(cached({"input_tokens": 10}))
        with self.assertRaises(ValueError):
            cached({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 11}})

    def test_progress_is_not_end(self):
        events = [
            (1, {"type": "prompt_processing.start"}),
            (3, {"type": "prompt_processing.progress", "progress": 0.9}),
            (4, {"type": "chat.end", "result": {"stats": {"input_tokens": 100}}}),
        ]
        data = phase(events)
        self.assertIsNone(data["prefill_seconds"])
        self.assertEqual(data["progress_rate"], 45)

    def test_unmatched_inputs(self):
        group = {name: {"input": 100, "cached": 0} for name in ("prime", "repeat", "control")}
        group["repeat"]["cached"] = 80
        self.assertEqual(summarize([group])["wins"], 1)
        group["control"]["input"] = 99
        with self.assertRaises(ValueError):
            summarize([group])

    def test_published_measurements(self):
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "specs/001-agent/data/cache.json"
        evidence = json.loads(path.read_text())
        settings = evidence["settings"]
        self.assertEqual(len(evidence["phases"]), settings["blocks"])
        for length in settings["lengths"]:
            groups = evidence["groups"][str(length)]
            self.assertEqual(len(groups), settings["blocks"])
            self.assertGreaterEqual(summarize(groups)["wins"], settings["min_wins"])

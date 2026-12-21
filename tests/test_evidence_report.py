import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.evidence.report import summarize


def incident(variant, seed=10, **fields):
    return {
        "seed": seed,
        "variant": variant,
        "stop": "final",
        "seconds": 2.5,
        "ordered": True,
        "first": True,
        "last": True,
        "exact": True,
        "events": [],
        **fields,
    }


class EvidenceReportTests(unittest.TestCase):
    def report(self, *rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "series.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            return summarize(path)

    def test_strict_outcome_and_separate_catalog_and_costs(self):
        report = self.report(
            {"revision": "abc"},
            {"catalog": "lazy", "schemas": 4, "usage": {"prompt_tokens": 400}},
            incident("before", exact=False),
            incident("after"),
            incident("before", seed=11, ordered=False),
            incident(
                "after",
                seed=11,
                stop="error",
                events=[
                    {"kind": "summary", "usage": {"prompt_tokens": 55, "completion_tokens": 7}},
                    {"kind": "turn", "compacted": True, "usage": {"prompt_tokens": 26}},
                    {"kind": "turn", "usage": None},
                ],
            ),
        )
        self.assertTrue(report["paired"])
        self.assertEqual(report["seed_ids"], [10, 11])
        self.assertEqual(report["catalog"]["lazy"]["prompt_tokens"], 400)
        before, after = (report["variants"][key] for key in ("before", "after"))
        self.assertEqual((before["passed"], after["passed"]), (0, 1))
        self.assertEqual(before["both_markers"], 2)
        self.assertEqual(after["requests"], 3)
        self.assertEqual(after["requests_without_complete_usage"], 2)
        self.assertEqual(after["prompt_tokens"], 81)
        self.assertEqual(after["completion_tokens"], 7)
        self.assertEqual(after["compactions"], 1)
        self.assertEqual(after["summaries"]["prompt_tokens"], 55)
        self.assertEqual(after["seconds"], 5.0)
        self.assertEqual(after["stops"], {"final": 1, "error": 1})

    def test_refactor_uses_passed_and_labels_single_variant(self):
        report = self.report(
            {
                "attempt": 1,
                "variant": "after",
                "stop": "final",
                "seconds": 1,
                "passed": True,
                "requests": 2,
                "events": [{"kind": "turn", "usage": None}],
            }
        )
        self.assertFalse(report["paired"])
        self.assertEqual(report["attempt_ids"], [1])
        variant = report["variants"]["after"]
        self.assertEqual(variant["passed"], 1)
        self.assertEqual(variant["requests_without_events"], 1)
        self.assertEqual(variant["requests_without_complete_usage"], 2)
        self.assertIsNone(variant["prompt_tokens"])

    def test_mismatched_and_duplicate_pairing_keys_fail(self):
        with self.assertRaisesRegex(ValueError, "different pairing keys"):
            self.report(incident("before"), incident("after", seed=20))
        with self.assertRaisesRegex(ValueError, "duplicate before pairing key"):
            self.report(incident("before"), incident("before"))

    def test_replay_surfaces_compactions_during_fixed_calls_and_final_usage(self):
        row = incident(
            "after",
            experiment="replay",
            compactions=3,
            first_in_prompt=True,
            last_in_prompt=True,
            events=[
                {"kind": "summary", "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
                {"kind": "turn", "usage": {"prompt_tokens": 31, "completion_tokens": 3}},
            ],
        )
        report = self.report(row)
        self.assertEqual(report["series"], "replay")
        after = report["variants"]["after"]
        self.assertEqual(after["passed"], 1)
        self.assertEqual(after["compactions"], 3)
        self.assertEqual(after["first_marker_in_prompt"], 1)
        self.assertEqual(after["last_marker_in_prompt"], 1)
        self.assertEqual(after["prompt_tokens"], 41)
        self.assertEqual(after["final_requests"]["prompt_tokens"], 31)
        with self.assertRaisesRegex(ValueError, "mixed evidence series"):
            self.report(incident("before"), row)

    def test_extension_trials_require_discovery_and_exact_answer(self):
        row = {
            "seed": 44,
            "case": "file",
            "stop": "final",
            "seconds": 0.1,
            "events": [],
            "skill_loaded": True,
            "tool_loaded": True,
            "invoked": True,
            "contains": True,
            "exact": False,
            "passed": False,
        }
        result = self.report(row)["variants"]["after"]
        self.assertEqual(result["invoked"], 1)
        self.assertEqual(result["contains"], 1)
        self.assertEqual(result["passed"], 0)
        with self.assertRaises(ValueError):
            self.report(dict(row, passed=True))

    def test_external_checks_override_a_false_claim_of_success(self):
        with self.assertRaisesRegex(ValueError, "external checks"):
            self.report(
                {
                    "attempt": 1,
                    "variant": "after",
                    "events": [],
                    "stop": "final",
                    "seconds": 0.1,
                    "passed": True,
                    "checks": {"error": "failed"},
                }
            )

import json

import pytest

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


def build_report(tmp_path, *rows):
    path = tmp_path / "series.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return summarize(path)


def test_strict_outcome_and_separate_catalog_and_costs(tmp_path):
    report = build_report(
        tmp_path,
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
    assert report["paired"]
    assert report["seed_ids"] == [10, 11]
    assert report["catalog"]["lazy"]["prompt_tokens"] == 400
    before, after = (report["variants"][key] for key in ("before", "after"))
    assert (before["passed"], after["passed"]) == (0, 1)
    assert before["both_markers"] == 2
    assert after["requests"] == 3
    assert after["requests_without_complete_usage"] == 2
    assert after["prompt_tokens"] == 81
    assert after["completion_tokens"] == 7
    assert after["compactions"] == 1
    assert after["summaries"]["prompt_tokens"] == 55
    assert after["seconds"] == 5.0
    assert after["stops"] == {"final": 1, "error": 1}


def test_refactor_uses_passed_and_labels_single_variant(tmp_path):
    report = build_report(
        tmp_path,
        {
            "attempt": 1,
            "variant": "after",
            "stop": "final",
            "seconds": 1,
            "passed": True,
            "requests": 2,
            "events": [{"kind": "turn", "usage": None}],
        },
    )
    assert not report["paired"]
    assert report["attempt_ids"] == [1]
    variant = report["variants"]["after"]
    assert variant["passed"] == 1
    assert variant["requests_without_events"] == 1
    assert variant["requests_without_complete_usage"] == 2
    assert variant["prompt_tokens"] is None


def test_mismatched_and_duplicate_pairing_keys_fail(tmp_path):
    with pytest.raises(ValueError, match="different pairing keys"):
        build_report(tmp_path, incident("before"), incident("after", seed=20))
    with pytest.raises(ValueError, match="duplicate before pairing key"):
        build_report(tmp_path, incident("before"), incident("before"))


def test_replay_surfaces_compactions_during_fixed_calls_and_final_usage(tmp_path):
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
    report = build_report(tmp_path, row)
    assert report["series"] == "replay"
    after = report["variants"]["after"]
    assert after["passed"] == 1
    assert after["compactions"] == 3
    assert after["first_marker_in_prompt"] == 1
    assert after["last_marker_in_prompt"] == 1
    assert after["prompt_tokens"] == 41
    assert after["final_requests"]["prompt_tokens"] == 31
    with pytest.raises(ValueError, match="mixed evidence series"):
        build_report(tmp_path, incident("before"), row)


def test_extension_trials_require_discovery_and_exact_answer(tmp_path):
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
    result = build_report(tmp_path, row)["variants"]["after"]
    assert result["invoked"] == 1
    assert result["contains"] == 1
    assert result["passed"] == 0
    with pytest.raises(ValueError, match="inconsistent extension result"):
        build_report(tmp_path, dict(row, passed=True))


def test_external_checks_override_a_false_claim_of_success(tmp_path):
    with pytest.raises(ValueError, match="external checks"):
        build_report(
            tmp_path,
            {
                "attempt": 1,
                "variant": "after",
                "events": [],
                "stop": "final",
                "seconds": 0.1,
                "passed": True,
                "checks": {"error": "failed"},
            },
        )

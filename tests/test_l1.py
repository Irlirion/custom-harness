import json

import pytest

from benchmarks.client import DEFAULT_CONFIG, read_config, validate
from benchmarks.l1.audit import evaluate
from benchmarks.l1.dataset import generate


@pytest.fixture
def settings():
    return read_config(DEFAULT_CONFIG)["l1"]


@pytest.fixture
def dataset(settings):
    return read_config(DEFAULT_CONFIG.parent / settings["fixture"])


@pytest.fixture
def tasks(dataset, settings):
    return list(generate(42, dataset, settings))


@pytest.fixture
def task(tasks):
    return next(t for t in tasks if t.case == "lookup")


@pytest.fixture
def registry(task, dataset, settings):
    return task.registry(dataset, settings)


def test_ranking_and_missing(task, registry):
    assert len(task.entries) == 30
    assert registry.search(task.alias)["matches"] == []
    hits = registry.search(f"{task.target.domain} {task.target.field}")["matches"]
    assert hits[0]["id"] == task.target.id
    assert len(hits) > 1
    assert "parameters" not in hits[0]


def test_permissions(task, registry):
    args = json.dumps({"id": task.target.id, "args": {"name": task.record}})
    assert registry.execute("invoke", args)["error"] == "load_required"
    assert "error" in registry.execute("load", '{"id":"unknown"}')
    assert "error" in registry.execute("invoke", "{")


def test_replay(settings, dataset, task, registry):
    target = task.target
    query = f"{target.domain} {target.field}"
    steps = []
    calls = [
        ("search", {"query": query}),
        ("load", {"id": target.id}),
        ("invoke", {"id": target.id, "args": {"name": task.record}}),
    ]
    for name, args in calls:
        fn = {"name": name, "arguments": json.dumps(args)}
        call = {"type": "function", "id": name, "function": fn}
        steps.append(
            {
                "role": "assistant",
                "finish": "tool_calls",
                "tool_calls": [call],
                "reply_id": name,
                "reply": registry.execute(name, fn["arguments"]),
            }
        )
    steps.append({"role": "assistant", "finish": "stop", "content": target.value})
    assert evaluate(task, steps, dataset, settings) == (True, True)
    assert evaluate(task, steps[-1:], dataset, settings) == (False, True)
    steps[-2]["reply"]["value"] = "forged"
    with pytest.raises(ValueError, match="inconsistent_reply"):
        evaluate(task, steps, dataset, settings)


@pytest.mark.parametrize(
    ("overrides", "reason", "error"),
    [
        ({}, "stop", "bad_finish"),
        ({}, "tool_calls", "bad_id"),
        ({"role": "tool"}, "stop", "wrong_role"),
        ({"tool_calls": False, "content": "x"}, "stop", "bad_calls"),
    ],
)
def test_invalid_protocol(overrides, reason, error):
    call = {"type": "function", "id": "x", "function": {"name": "search", "arguments": "{}"}}
    message = {"role": "assistant", "tool_calls": [call], **overrides}
    with pytest.raises(ValueError, match=error):
        validate(message, reason, {"x"})


def test_isolation_and_schema(settings, dataset, task, registry):
    target = task.target
    registry.execute("load", json.dumps({"id": target.id}))
    invalid = json.dumps({"id": target.id, "args": {"name": task.record, "extra": True}})
    assert registry.execute("invoke", invalid)["error"] == "invalid_args"
    other = task.registry(dataset, settings)
    assert other.execute("invoke", invalid)["error"] == "load_required"


def test_holdout_and_uniqueness(dataset, tasks):
    targets = [task.target for task in tasks if task.target]
    pairs = {(target.domain, target.field) for target in targets}
    assert len(pairs) == len(targets)
    for task in tasks:
        if task.target:
            assert task.target.domain in dataset["holdout_domains"]
            assert task.target.value not in task.prompt
            assert task.target.id not in task.prompt


def test_report_rejects_partial_run(settings, dataset):
    from benchmarks.l1.audit import report

    header = {"settings": settings, "fixture": dataset, "seed": 42}
    with pytest.raises(ValueError, match="shorter than"):
        report([header])

"""Generate reproducible synthetic records, independently of model output."""

import itertools
import random
from dataclasses import dataclass

from .catalog import Entry, Registry


@dataclass
class Task:
    case: str
    block: int
    prompt: str
    entries: list[Entry]
    target: Entry | None
    record: str
    scope: str
    alias: str

    def registry(self, fixture, settings):
        return Registry(self.entries, self.record, self.scope, fixture, settings["top_k"])


def generate(seed, fixture, settings):
    rng = random.Random(seed)
    pairs = list(itertools.product(fixture["domains"], fixture["properties"]))
    if len(set(pairs)) != settings["catalog_size"] or len(set(pairs)) != len(pairs):
        raise ValueError("invalid_catalog")
    pool = [p for p in pairs if p[0] in fixture["holdout_domains"]]
    cases = fixture["cases"]
    if len(cases) != len(set(cases)) or set(cases) != {"lookup", "retry", "absent", "recovery"}:
        raise ValueError("invalid_scenarios")
    if len(pool) < (len(cases) - 1) * settings["blocks"]:
        raise ValueError("insufficient_holdout")
    if not 0 < settings["min_per_case"] <= settings["blocks"]:
        raise ValueError("invalid_min_per_case")
    if not 0 < settings["min_total"] <= settings["blocks"] * len(cases):
        raise ValueError("invalid_min_total")
    rng.shuffle(pool)
    for block in range(settings["blocks"]):
        for case in rng.sample(cases, len(cases)):
            ids = rng.sample(range(1000, 10000), len(pairs))
            values = rng.sample(range(100000, 1000000), len(pairs))
            entries = [
                Entry(f"t{i}", *pair, f"V{v}")
                for i, pair, v in zip(ids, pairs, values, strict=True)
            ]
            alias = f"op{rng.randrange(100000)}"
            record = f"obj{rng.randrange(100000)}"
            scope = f"p{rng.randrange(10000)}" if case == "recovery" else ""
            target = None
            if case == "absent":
                prompt = fixture["absent"].format(alias=alias, missing=fixture["missing"])
            else:
                target = entries[pairs.index(pool.pop())]
                prompt = fixture["task"].format(
                    domain=target.domain, property=target.field, name=record
                )
                if case == "retry":
                    prompt = fixture["retry"].format(alias=alias) + prompt
            yield Task(case, block, prompt, entries, target, record, scope, alias)

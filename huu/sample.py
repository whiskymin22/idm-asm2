"""Pick the 20-claim early handoff, stratified by dataset and label."""

from __future__ import annotations

import random

from huu.data import load_claims

# RAWFC: two claims from each of the three labels.
# LIAR-RAW: one claim from each of the six labels.
# WeiboEval: the remaining eight, covering all three labels.
QUOTAS = {
    "RAWFC": {"false": 2, "half-true": 2, "true": 2},
    "LIAR-RAW": {
        "pants-fire": 1,
        "false": 1,
        "barely-true": 1,
        "half-true": 1,
        "mostly-true": 1,
        "true": 1,
    },
    "WeiboEval": {"false": 3, "half-true": 2, "true": 3},
}


def select_sample(split: str = "test", seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    chosen = []
    for dataset, quota in QUOTAS.items():
        claims = load_claims(dataset, split)
        for label, count in quota.items():
            pool = [claim for claim in claims if claim["gold"] == label]
            pool.sort(key=lambda claim: claim["claim_id"])
            if len(pool) < count:
                raise ValueError(f"{dataset} has {len(pool)} {label} claims, need {count}.")
            rng.shuffle(pool)
            for claim in pool[:count]:
                chosen.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "claim_id": claim["claim_id"],
                        "gold": claim["gold"],
                    }
                )
    return chosen

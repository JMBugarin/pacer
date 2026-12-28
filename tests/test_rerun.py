"""The repeat of the test hour must equal the published run in everything but time."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).parents[1] / "results"
TIMES = {"wall_s", "ns_per_decision", "victim_ns"}


def read_runs(path: Path) -> dict[tuple, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    runs = {
        (r["trace"], r["label"], json.dumps(r["params"], sort_keys=True), r["cap_frac"]): {
            k: v for k, v in r.items() if k not in TIMES
        }
        for r in rows
    }
    assert len(runs) == len(rows)
    return runs


def test_repeat_has_the_same_counts():
    published = read_runs(RESULTS / "final_test.jsonl")
    repeat = read_runs(RESULTS / "rerun" / "final_test.jsonl")
    assert len(published) == 272
    assert repeat == published

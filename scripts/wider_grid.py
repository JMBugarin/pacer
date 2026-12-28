"""Select on validation only, replay changed winners and compare with the original test runs."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from pacer.report import (
    CAPS,
    TRACES,
    best_configs,
    best_heuristic,
    index,
    paired_ci,
    read,
    test_spec,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", type=Path, help="Reuse matching held-out rows from this JSONL")
    args = parser.parse_args()
    spec = json.loads(Path("configs/validation_extra.json").read_text())
    extra = read("results/validation_extra.jsonl")
    expected = {(t, c, p["label"]) for t in TRACES for c in CAPS for p in spec["policies"]}
    if len(extra) != len(expected) or set(index(extra)) != expected:
        raise ValueError("Missing, duplicate or unexpected validation results")
    by_label = {p["label"]: p for p in spec["policies"]}
    for row in extra:
        cfg = by_label[row["label"]]
        if (
            row["params"] != cfg["params"]
            or row["policy"] != cfg["name"]
            or row["window"] != [2700, 3600]
        ):
            raise ValueError(f"Unexpected validation setting for {row['label']}")
    original = read("results/validation_heuristics.jsonl")
    best = best_configs(original + extra)
    previous = best_configs(original)
    replay = test_spec(best, TRACES)
    changed = []
    for policy in replay["policies"]:
        if "traces" not in policy:
            continue
        key = policy["traces"][0], policy["caps"][0], policy["name"]
        if best[key]["params"] != previous[key]["params"]:
            changed.append(policy)
    replay["policies"] = changed
    path = Path("configs/test_extra.json")
    path.write_text(json.dumps(replay, indent=1) + "\n")
    output = Path("results/test_extra.jsonl")
    wanted = {(p["traces"][0], p["caps"][0], p["name"]): p for p in changed}
    rows = read(args.reuse) if args.reuse else []
    done = index(rows)
    missing = [p for key, p in wanted.items() if key not in done]
    if missing:
        with tempfile.TemporaryDirectory() as tmp:
            pending = Path(tmp) / "pending.json"
            result = Path(tmp) / "pending.jsonl"
            pending.write_text(json.dumps({**replay, "policies": missing}))
            subprocess.run(
                [
                    "target/release/pacer",
                    "sweep",
                    "--spec",
                    str(pending),
                    "--out",
                    str(result),
                    "--threads",
                    "2",
                ],
                check=True,
            )
            rows.extend(read(result))
    fresh = index(rows)
    if len(rows) != len(wanted) or fresh.keys() != wanted.keys():
        raise ValueError("Incomplete, unexpected or duplicate test replay")
    ix = index(read("results/final_test.jsonl"))
    for key, row in fresh.items():
        if (
            row["params"] != wanted[key]["params"]
            or row["window"] != [3600, 7200]
            or row["policy"] != key[2]
        ):
            raise ValueError(f"Wrong test setting for {key}")
    ix.update(fresh)
    output.write_text("".join(json.dumps(fresh[k], separators=(",", ":")) + "\n" for k in wanted))
    print(f"{len(changed)} changed settings")
    for t in TRACES:
        for c in CAPS:
            baseline = best_heuristic(ix, t, c)
            diff, lo, hi = paired_ci(ix[t, c, "pacer"], baseline)
            outcome = "win" if lo > 0 else "loss" if hi < 0 else "tie"
            print(t, c, baseline["label"], outcome, *(round(100 * x, 4) for x in (diff, lo, hi)))


if __name__ == "__main__":
    main()

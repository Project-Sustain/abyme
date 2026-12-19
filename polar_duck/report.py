"""Markdown results table (ours next to the paper's Tables 1, 2, 3, 8) and paired bootstrap CIs of the arm differences.
Plain script: python -m abyme.polar_duck.report [--runs abyme/polar_duck/runs] [--seed 0]   (prints to stdout)"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

NAMES = ["aida", "msnbc", "aquaint", "ace2004", "cweb", "wiki"]
STAGES = [("Wikipedia", "s3"), ("fine-tuned", "aida")]
ROWS = [("Duck", "duck", "cand"), ("w/o types", "notypes", "cand"), ("cartesian", "cartesian", "cand"), ("w/o candidate set", "duck", "nocand")]
# paper Tables 1/3 (Wikipedia) and 8/1 (fine-tuned): AIDA MSNBC AQUAINT ACE2004 CWEB WIKI Avg
PAPER = {("Duck", "s3"): [91.0, 95.1, 91.3, 95.4, 76.9, 86.1, 89.3], ("w/o types", "s3"): [85.0, 93.1, 87.5, 87.5, 73.6, 84.5, 85.2],
         ("cartesian", "s3"): [90.6, 94.9, 91.3, 95.0, 76.5, 85.1, 88.9], ("w/o candidate set", "s3"): [87.4, 89.9, 85.2, 88.8, 69.1, 82.0, 83.7],
         ("Duck", "aida"): [93.7, 94.6, 91.3, 95.0, 78.2, 85.9, 89.8], ("w/o types", "aida"): [89.1, 92.5, 87.4, 87.1, 74.9, 83.8, 85.8],
         ("cartesian", "aida"): [92.1, 94.0, 90.6, 95.4, 77.5, 85.5, 89.2], ("w/o candidate set", "aida"): [90.9, 90.5, 86.3, 89.2, 71.1, 81.9, 85.0]}
PERSHINA = {"s3": 94.3, "aida": 96.4}  # Table 2, Duck AIDA on the Pershina candidates


def bootstrap(diffs, B=1000, seed=0):
    """diffs: {dataset: per-mention (a - b) correctness differences}. Mentions are resampled within each dataset (the same resample
    for every statistic); returns {dataset | 'avg': (mean, lo, hi)} in F1 points, the CI being the 2.5/97.5 percentiles."""
    rng = np.random.default_rng(seed)
    obs, boot = {}, {}
    for n, d in diffs.items():
        obs[n], boot[n] = d.mean(), d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    obs["avg"], boot["avg"] = np.mean(list(obs.values())), np.mean(list(boot.values()), 0)
    return {n: (100 * obs[n], *(100 * np.percentile(boot[n], [2.5, 97.5]))) for n in obs}


def paired(a, b):
    """Per-dataset (a - b) correctness arrays of two per-mention result frames (dataset, id, correct), matched on (dataset, id)."""
    j = a.join(b, on=["dataset", "id"], suffix="_b")
    assert len(j) == len(a) == len(b), "the two result files cover different mentions"
    return {n: (g["correct"].cast(int) - g["correct_b"].cast(int)).to_numpy() for n in NAMES if len(g := j.filter(pl.col("dataset") == n))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path(__file__).parent / "runs"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs, ledger = Path(a.runs), {}
    for line in (runs / "ledger.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["seed"] == a.seed:
            ledger[r["arm"], r["stage"], r["variant"]] = r  # later lines win
    fmt = lambda xs: " | ".join("n/a" if x is None else f"{x:.1f}" for x in xs)
    print("| Method | | AIDA | MSNBC | AQUAINT | ACE2004 | CWEB | WIKI | Avg |\n|---|---|---|---|---|---|---|---|---|")
    for stage_name, st in STAGES:
        for name, arm, var in ROWS:
            r = ledger.get((arm, st, var))
            print(f"| {name} ({stage_name}) | ours | " + fmt([r["f1"][n] for n in NAMES] + [r["avg"]] if r else [None] * 7) + " |")
            print(f"| | paper | {fmt(PAPER[name, st])} |")
    print("\nPershina candidates, AIDA (Table 2)\n\n| Model | ours | paper |\n|---|---|---|")
    for stage_name, st in STAGES:
        r = ledger.get(("duck", st, "pershina"))
        print(f"| Duck ({stage_name}) | {fmt([r['f1']['aida'] if r else None])} | {PERSHINA[st]} |")
    print("\nPaired mention-level bootstrap (1000 resamples, seed 0): mean difference in F1 points [95% CI]\n")
    print("| Comparison | Model | " + " | ".join(n.upper() for n in NAMES) + " | Avg |\n|---|---|" + "---|" * 7)
    for other in ("notypes", "cartesian"):
        for stage_name, st in STAGES:
            p = [runs / arm / f"seed{a.seed}" / st / "results" / "cand.parquet" for arm in ("duck", other)]
            if not all(x.exists() for x in p):
                print(f"| Duck - {other} | {stage_name} | missing results |")
                continue
            b = bootstrap(paired(*map(pl.read_parquet, p)))
            print(f"| Duck - {other} | {stage_name} | " + " | ".join(f"{b[n][0]:+.2f} [{b[n][1]:+.2f}, {b[n][2]:+.2f}]" if n in b else "n/a" for n in NAMES + ["avg"]) + " |")


if __name__ == "__main__":
    main()

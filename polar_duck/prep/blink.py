"""BLINK KILT-format pairs -> blink_train.parquet (1M uniform sample, in-KB) and blink_dev.parquet (all in-KB)."""
import json
import random
import time
from pathlib import Path

import polars as pl

DATA = Path("/s/chopin/f/proj/fineET/fturner/data/duck")
COLS = ["id", "left", "mention", "right", "gold"]


def read_pairs(path, kb):
    """Yield (row, in_kb) per line; row = (id, left, mention, right, gold)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            m = d["meta"]
            gold = int(d["output"][0]["provenance"][0]["wikipedia_id"])
            yield (d["id"], m["left_context"], m["mention"], m["right_context"], gold), gold in kb


def sample_in_kb(path, kb, k, seed):
    """Reservoir sample (algorithm R) of k in-KB pairs in one pass, so 9M rows are never held in memory."""
    rng, res, n, total = random.Random(seed), [], 0, 0
    for row, ok in read_pairs(path, kb):
        total += 1
        if not ok:
            continue
        if n < k:
            res.append(row)
        elif (j := rng.randrange(n + 1)) < k:
            res[j] = row
        n += 1
    return res, n, total


def build(data=DATA, train_n=1_000_000, seed=0):
    t0 = time.time()
    kb = set(pl.read_parquet(data / "entities.parquet", columns=["wikipedia_id"])["wikipedia_id"])
    raw = data / "raw" / "blink"
    for name, k in [("train", train_n), ("dev", None)]:
        rows, n, total = sample_in_kb(raw / f"blink-{name}-kilt.jsonl", kb, k if k else float("inf"), seed)
        df = pl.DataFrame(rows, schema=dict(id=pl.Utf8, left=pl.Utf8, mention=pl.Utf8, right=pl.Utf8, gold=pl.Int64), orient="row")
        df.write_parquet(data / f"blink_{name}.parquet")
        print(f"{name}: {total} pairs, {n} in KB ({n / total:.1%}), wrote {len(df)} rows ({time.time() - t0:.0f}s)")
        for r in df.head(2).iter_rows(named=True):
            print({c: (v[-60:] if c == "left" else v[:60] if c == "right" else v) for c, v in r.items()})


if __name__ == "__main__":
    build()

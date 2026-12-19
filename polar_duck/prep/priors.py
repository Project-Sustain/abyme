"""ReFinED pem.lmdb -> priors.parquet: top-3 KILT wikipedia_ids per normalised mention, only for training mentions."""
import json
import time
from pathlib import Path

import lmdb
import polars as pl

from abyme.polar_duck import norm_mention

DATA = Path("/s/chopin/f/proj/fineET/fturner/data/duck")


def build(data=DATA, pem=None, k=3):
    t0 = time.time()
    ents = pl.read_parquet(data / "entities.parquet", columns=["wikipedia_id", "qid"]).drop_nulls("qid")
    q2w = dict(zip(ents["qid"], ents["wikipedia_id"]))
    train = pl.concat([pl.read_parquet(data / f, columns=["mention", "gold"]) for f in ("blink_train.parquet", "eval/aida_train.parquet")])
    train = train.with_columns(key=pl.col("mention").map_elements(norm_mention, return_dtype=pl.Utf8))
    env = lmdb.open(str(pem or data / "raw" / "refined" / "pem.lmdb"), subdir=False, lock=False, readonly=True, max_dbs=1)
    keys, cands = [], []
    with env.begin() as txn:
        for key in train["key"].unique().to_list():
            v = txn.get(key.encode()) if key else None  # lmdb rejects empty keys
            if v is None:
                continue
            # value is JSON [[qid, p], ...]; drop QIDs outside KILT, then keep the top k by p
            c = [q2w[q] for q, p in sorted(json.loads(v), key=lambda x: -x[1]) if q in q2w][:k]
            if c:
                keys.append(key)
                cands.append(c)
    out = pl.DataFrame(dict(mention=keys, cands=cands), schema=dict(mention=pl.Utf8, cands=pl.List(pl.Int64)))
    out.write_parquet(data / "priors.parquet")
    j = train.join(out.rename(dict(mention="key")), on="key", how="left")
    has = j["cands"].is_not_null()
    print(f"{len(train)} training mentions, {train['key'].n_unique()} unique keys, {len(out)} priors written ({time.time() - t0:.0f}s)")
    print(f"mentions with >=1 prior {has.mean():.1%}; mean cands {j['cands'].list.len().fill_null(0).mean():.2f} "
          f"(over those with a prior {j['cands'].list.len().mean():.2f}); gold is top-1 for "
          f"{(j['cands'].list.first() == j['gold']).filter(has).mean():.1%} of those")


if __name__ == "__main__":
    build()

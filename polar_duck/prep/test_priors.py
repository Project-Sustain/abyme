import json
import tempfile
import time
from pathlib import Path

import lmdb
import polars as pl

from abyme.polar_duck import norm_mention
from abyme.polar_duck.prep.priors import build

t0 = time.time()
tmp = Path(tempfile.mkdtemp())
(tmp / "eval").mkdir()
pl.DataFrame(dict(wikipedia_id=[10, 20, 30, 40], title=list("abcd"), qid=["Q1", "Q2", "Q3", None], text=[""] * 4)).write_parquet(tmp / "entities.parquet")
mk = lambda ms, gs: pl.DataFrame(dict(mention=ms, gold=gs), schema=dict(mention=pl.Utf8, gold=pl.Int64))
mk(["The Berlin.", "Zzz"], [20, 10]).write_parquet(tmp / "blink_train.parquet")
mk(["BERLIN", "Obama's", "x"], [10, 30, 40]).write_parquet(tmp / "eval" / "aida_train.parquet")
assert norm_mention("The Berlin.") == norm_mention("BERLIN") == "berlin" and norm_mention("Obama's") == "obama" and norm_mention("Café") == "cafe"
env = lmdb.open(str(tmp / "pem.lmdb"), subdir=False, map_size=1 << 24, max_dbs=1)  # same writer settings as ReFinED: JSON bytes
with env.begin(write=True) as txn:
    txn.put(b"berlin", json.dumps([["Q9", 0.6], ["Q2", 0.3], ["Q1", 0.05], ["Q3", 0.04], ["Q1", 0.01]]).encode())  # Q9 is not in KILT
    txn.put(b"obama", json.dumps([["Q3", 1.0]]).encode())
    txn.put(b"x", json.dumps([["Q9", 1.0]]).encode())  # only non-KILT -> no prior
env.close()
build(tmp, pem=tmp / "pem.lmdb")
p = pl.read_parquet(tmp / "priors.parquet")
d = dict(zip(p["mention"], p["cands"].to_list()))
assert d == {"berlin": [20, 10, 30], "obama": [30]}, d  # Q9 dropped, descending p, top-3
print("ok", f"{time.time() - t0:.1f}s")

import json
import tempfile
import time
from pathlib import Path

import polars as pl

from abyme.polar_duck.prep.blink import build

t0 = time.time()
tmp = Path(tempfile.mkdtemp())
(tmp / "raw" / "blink").mkdir(parents=True)
pl.DataFrame(dict(wikipedia_id=[1, 2, 3], title=["a", "b", "c"], qid=[None] * 3, text=[""] * 3)).write_parquet(tmp / "entities.parquet")
rec = lambda i, g: json.dumps(dict(id=f"x-{i}", input="", output=[dict(provenance=[dict(wikipedia_id=str(g), title="t")])],
                                   meta=dict(left_context=f"L{i}", mention=f"M{i}", right_context=f"R{i}")))
for name, n in [("train", 50), ("dev", 10)]:
    (tmp / "raw" / "blink" / f"blink-{name}-kilt.jsonl").write_text("\n".join(rec(i, 1 + i % 4) for i in range(n)) + "\n")  # gold 4 is not in the KB
build(tmp, train_n=10, seed=0)
tr, dv = pl.read_parquet(tmp / "blink_train.parquet"), pl.read_parquet(tmp / "blink_dev.parquet")
assert len(tr) == 10 and tr["id"].n_unique() == 10 and set(tr["gold"]) <= {1, 2, 3} and tr.columns == ["id", "left", "mention", "right", "gold"]
assert len(dv) == 8 and dv["gold"].dtype == pl.Int64 and set(dv["gold"]) == {1, 2, 3}  # 10 lines, i%4==3 dropped (i=3,7)
assert tr.row(0)[1][0] == "L" and tr.row(0)[3][0] == "R"
build(tmp, train_n=10, seed=0)
assert pl.read_parquet(tmp / "blink_train.parquet").equals(tr)  # fixed seed -> same sample
print("ok", f"{time.time() - t0:.1f}s")

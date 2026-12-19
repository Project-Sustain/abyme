"""Tests for eval.py: InKB scoring by hand, then the cand / pershina / nocand variants end to end on toy data. Prints ok."""
import json
import tempfile
import time
from pathlib import Path

from abyme.polar_duck.test_mine import toy  # noqa: E402  (sets CUDA_VISIBLE_DEVICES before torch is imported)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from abyme.polar_duck import eval as ev  # noqa: E402
from abyme.polar_duck import train  # noqa: E402
from abyme.polar_duck.mine import load_trained  # noqa: E402

t0 = time.time()
# hand case: hit; wrong pick; null gold; gold outside the list; empty list; hit.  F1 = 2/6, recall = 3/6
df = pl.DataFrame(dict(id=list("abcdef"), gold=[10, 11, None, 12, 13, 14], candidates=[[10, 20], [11, 20], [10], [20, 30], [], [14]]))
res, recall = ev.score(df, [10, 20, 10, 20, None, 14], "candidates")
assert res["correct"].to_list() == [True, False, False, False, False, True] and len(res) == 6
assert abs(res["correct"].mean() - 2 / 6) < 1e-12 and abs(recall - 0.5) < 1e-12

tmp = Path(tempfile.mkdtemp())
cfg_of = toy(tmp)
d = tmp / "data" / "duck" / "eval"
m = pl.read_parquet(d / "msnbc.parquet")  # a null gold and an empty list must stay in the file's denominator
m = m.with_columns(gold=pl.Series([None] + m["gold"].to_list()[1:], dtype=pl.Int64), candidates=pl.Series([m["candidates"][0]] + [[]] + m["candidates"].to_list()[2:], dtype=pl.List(pl.Int64)))
m.write_parquet(d / "msnbc.parquet")


def go(*ov):
    cfg = cfg_of("duck", *ov)
    tok, model, _, device = load_trained(cfg)
    kb = train.load_kb(cfg)
    return cfg, tok, model, device, kb, ev.run(cfg, tok, model, device, kb)


def back(cfg, v):
    r = Path(cfg.run_dir) / "s1" / "results"
    return pl.read_parquet(r / f"{v}.parquet"), json.loads((r / f"{v}.json").read_text())


cfg, tok, model, device, kb, summ = go()
r, j = back(cfg, "cand")
assert j == summ and set(r["dataset"]) == set(ev.NAMES) and len(r) == 150 and all(v == 25 for v in summ["n"].values())
ms = r.filter(pl.col("dataset") == "msnbc")
assert not ms["correct"][0] and not ms["correct"][1] and ms["pred_wid"][1] is None  # null gold and empty list are wrong, not dropped
for n in ev.NAMES:
    assert abs(summ["f1"][n] - 100 * r.filter(pl.col("dataset") == n)["correct"].mean()) < 1e-9
assert abs(summ["avg"] - np.mean(list(summ["f1"].values()))) < 1e-9 and 0 < summ["cand_recall"]["aida"] <= 1
cands = {(n, i): c for n in ev.NAMES for i, c in zip(*pl.read_parquet(d / f"{n}.parquet")[["id", "candidates"]].to_dict(as_series=False).values())}
assert all(p in cands[n, i] for n, i, p in zip(r["dataset"], r["id"], r["pred_wid"]) if p is not None)
line = json.loads((tmp / "ledger.jsonl").read_text().splitlines()[-1])
assert line["arm"] == "duck" and line["variant"] == "cand" and line["stage"] == "s1" and line["f1"] == summ["f1"] and "date" in line and "commit" in line

*_, summ = go("variant=pershina")
r, j = back(cfg, "pershina")
pers = pl.read_parquet(d / "aida.parquet")["pershina"].to_list()
assert set(r["dataset"]) == {"aida"} and summ["avg"] is None and all(p in c for p, c in zip(r["pred_wid"], pers))

# nocand: the argmax over the whole KB (entity_vecs.npy written by this run, read back by the next)
cfg, tok, model, device, kb, summ = go("variant=nocand", "save_vecs=true")
assert (Path(cfg.run_dir) / "s1" / "entity_vecs.npy").exists()
*_, summ2 = go("variant=nocand")
assert summ2["f1"] == summ["f1"]
r, _ = back(cfg, "nocand")
vecs, wids = torch.from_numpy(np.load(Path(cfg.run_dir) / "s1" / "entity_vecs.npy")).float(), list(kb.wid2eid)
a = pl.read_parquet(d / "aida.parquet")
sc = train.encode_mentions(model, tok, a, cfg.n_m_eval, 8, "cpu").float() @ vecs.T
p = r.filter(pl.col("dataset") == "aida")["pred_wid"].to_list()
assert all(sc[i, wids.index(w)] >= sc[i].max() - 1e-2 * max(1, sc[i].abs().max()) for i, w in enumerate(p))  # fp16 keys: ties within rounding

# report.bootstrap (paired, resampled within dataset): synthetic arms with a known gap of +0.06 (aida) / 0 (msnbc); CI covers it, and 0 is excluded only for the real gap
from abyme.polar_duck import report  # noqa: E402
rng = np.random.default_rng(1)
a = {"aida": (rng.random(5000) < 0.86).astype(int), "msnbc": (rng.random(3000) < 0.9).astype(int)}
b = {"aida": a["aida"] - (rng.random(5000) < 0.06), "msnbc": a["msnbc"].copy()}  # b flips ~6% of aida mentions from right to wrong, msnbc identical
b["aida"] = np.where(a["aida"] == 1, b["aida"], 0)
true = {n: (a[n] - b[n]).mean() * 100 for n in a}
bs = report.bootstrap({n: a[n] - b[n] for n in a})
assert all(bs[n][1] <= true[n] <= bs[n][2] for n in a) and bs["aida"][1] > 0 and bs["msnbc"][:3] == (0, 0, 0)
assert abs(bs["avg"][0] - np.mean(list(true.values()))) < 1e-9 and bs["avg"][1] <= bs["avg"][0] <= bs["avg"][2]
p = report.paired(pl.DataFrame(dict(dataset="aida", id=["x", "y"], correct=[True, False])), pl.DataFrame(dict(dataset="aida", id=["y", "x"], correct=[True, True])))
assert sorted(p["aida"].tolist()) == [-1, 0]  # matched on id, not row order
print(f"ok ({time.time() - t0:.0f}s)")

# run from seedrec/: ../../envs/seedrec/bin/python -B -m harness.test_evaluate
import pandas as pd
import numpy as np
from harness.evaluate import create_golds_table, score, score_hops, select_rows, validate_rankings
from harness.hops import nearest_gold_hops

entities = pd.DataFrame({"entity": list("ABCDEF"), "train_golds": [5, 4, 3, 2, 1, 0], "homonyms": 0})

def gold(e): return {"entity": e, "role": "named", "span": None, "hops": 1, "predicates": []}
qa = pd.DataFrame({"id": ["1", "2", "3"], "subset": [True, True, False],
                   "golds": [[gold(e) for e in "ABC"], [gold(e) for e in "DE"], [gold("A")]]})
ranks = pd.DataFrame({"id": ["1", "2", "3"], "nodes": [list("ABDE"), [], ["A"]]})

# empty list passes validation; ids stay in the gold table with NaN rank
validate_rankings(entities, qa, ranks)
t = create_golds_table(entities.copy(), qa, ranks)
assert t["entity"].notna().all(), "NaN-entity row in gold table"
assert len(t) == 6
q2 = t[t["id"] == "2"]
assert q2["rank"].isna().all() and q2["list_len"].eq(0).all()

s = score(t, ["hits@5", "recall@5", "setf1", "f1@4"])
assert s.loc["2"].eq(0).all(), s.loc["2"]
assert s.index.tolist() == ["1", "2", "3"]

# 2 of 3 golds found in a 4-node list
assert abs(s.loc["1", "setf1"] - 2 * 2 / (4 + 3)) < 1e-12
# a list of exactly k nodes: setf1 == f1@k
assert abs(s.loc["1", "setf1"] - s.loc["1", "f1@4"]) < 1e-12

# subset selection drops non-subset questions and extra ranking lines
extra = pd.concat([ranks, pd.DataFrame({"id": ["9"], "nodes": [["F"]]})], ignore_index=True)
qs, rs = select_rows(qa, extra, "orig", True)
assert qs["id"].tolist() == ["1", "2"] and rs["id"].tolist() == ["1", "2"]
validate_rankings(entities, qs, rs)
qs, rs = select_rows(qa, extra, "orig", False)
assert len(qs) == 3 and len(rs) == 4
try:
    validate_rankings(entities, qs, rs)
    raise SystemExit("extra id should fail without subset")
except AssertionError:
    pass

# hops on the path A-B-C-D-E-F, with G unconnected
def csr(n, edges):
    nb = [sorted({v for e in edges for u, v in (e, e[::-1]) if u == i}) for i in range(n)]
    return np.r_[0, np.cumsum([len(x) for x in nb])].astype(np.int64), np.array([v for x in nb for v in x], np.int32), nb
path = csr(7, [(i, i + 1) for i in range(5)])
ents = pd.DataFrame({"entity": list("ABCDEFG")})
hq = pd.DataFrame({"id": ["1", "2", "3"], "golds": [[gold("A")], [gold("B")], [gold("A"), gold("F")]]})
hr = pd.DataFrame({"id": ["3", "1", "2"], "nodes": [list("CD"), list("ABDEG"), []]})   # row order differs from hq
h = score_hops(ents, hq, hr, ["seedhops@1", "seedhops@5", "seedfar@5"], hub_degree=10, graph=path[:2])
assert h.index.tolist() == ["1", "2", "3"]
assert h.loc["1"].tolist() == [0, (0 + 1 + 3 + 4 + 4) / 5, 2 / 5], h   # E is 4 hops away, G unreachable
assert h.loc["2"].tolist() == [4, 4, 1], h                             # empty list
assert h.loc["3"].tolist() == [2, 2, 0], h                             # nearest of two golds
w = score_hops(ents, hq, hr, ["wronghops@1", "wronghops@5"], hub_degree=10, graph=path[:2])
assert np.isnan(w.loc["1", "wronghops@1"]) and w.loc["1", "wronghops@5"] == (1 + 3 + 4 + 4) / 4, w   # golds left out
assert w.loc["2"].isna().all() and w.loc["3"].tolist() == [2, 2], w                                  # empty list: NaN

# star A-B, B-C, B-D, B-E: B is a hub (degree 4), so A-B is 1 hop but A-C is blocked without hubs
star = csr(7, [(1, 0), (1, 2), (1, 3), (1, 4)])
n = ["seedhops@3", "seedhops_nohub@3", "seedfar_nohub@3", "wronghops_nohub@3"]
h = score_hops(ents, hq[:1], pd.DataFrame({"id": ["1"], "nodes": [list("BCA")]}), n, hub_degree=3, graph=star[:2])
assert h.loc["1"].tolist() == [(1 + 2 + 0) / 3, (1 + 4 + 0) / 3, 1 / 3, (1 + 4) / 2], h

# numba BFS against a plain one, with and without the hub rule
rng = np.random.default_rng(0)
indptr, indices, nb = csr(60, [(i, 0) for i in range(1, 25)] + [tuple(e) for e in rng.integers(0, 60, (45, 2)) if e[0] != e[1]])
for hub in (0, 10):
    for _ in range(50):
        gs = rng.choice(60, 2, replace=False)
        d, layer = {int(g): 0 for g in gs}, [int(g) for g in gs]
        for depth in range(1, 4):
            layer = [v for v in {v for u in layer if not (hub and d[u] and len(nb[u]) > hub) for v in nb[u]} if v not in d]
            d |= {v: depth for v in layer}
        got = nearest_gold_hops(indptr, indices, gs, np.array([0, 2]), np.arange(60), np.array([0, 60]), 4, hub)
        assert got.tolist() == [d.get(i, 4) for i in range(60)], (hub, gs)

print("ok")

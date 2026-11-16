# run from seedrec/: ../envs/seedrec/bin/python -B -m harness.test_evaluate
import pandas as pd
from harness.evaluate import create_golds_table, score, select_rows, validate_rankings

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

print("ok")

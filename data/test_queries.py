'''
Plain asserts for data/queries.py on a tiny inline fixture (needs no real data).
Run from abyme/: env -u PYTHONPATH $ROOT/envs/abyme/bin/python -B -m data.test_queries
'''
import tempfile
from pathlib import Path

import polars as pl

from data.queries import load_bigbio_kb

gold = pl.DataFrame([("C001", 4), ("C002", 5), ("C004", 6), ("D001", 1), ("D001", 3), ("D002", 2)],
                    schema=["db_id", "concept_id"], orient="row")

# A mention per gold id with its context, unmapped ids and missing normalizations kept with no concepts.
# The é before the last mentions checks that offsets count characters, not bytes
norm = lambda *ids: [{"db_name": "MESH", "db_id": i} for i in ids]
doc = "x end-stage and liver é y z."
passages = [dict(id="p1", type="title", text=[doc[:15]], offsets=[[0, 15]]),
            dict(id="p2", type="abstract", text=[doc[16:]], offsets=[[16, len(doc)]])]
ents = [dict(id="e1", type="Chemical", text=["x"], offsets=[[0, 1]], normalized=norm("D001")),
        dict(id="e2", type="Disease", text=["end-stage", "liver"], offsets=[[2, 11], [16, 21]],
             normalized=norm("D002", "C002")),
        dict(id="e3", type="Disease", text=["y"], offsets=[[24, 25]], normalized=norm("-1")),
        dict(id="e4", type="Chemical", text=["z"], offsets=[[26, 27]], normalized=[])]
split = lambda ents: pl.DataFrame([dict(id="0", document_id="d1", passages=passages, entities=ents)])

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "q.parquet"
    split(ents).write_parquet(path)
    q = load_bigbio_kb(path, gold)
    assert q.columns == ["document_id", "mention_id", "left", "text", "right", "offsets", "type", "db_id",
                         "concept_ids"]
    assert q.select("mention_id", "left", "text", "right", "db_id", "concept_ids").rows() == [
        ("e1", "", "x", doc[1:], "D001", [1, 3]),
        ("e2", "x ", "end-stage liver", " é y z.", "D002", [2]),
        ("e2", "x ", "end-stage liver", " é y z.", "C002", [5]),
        ("e3", doc[:24], "y", " z.", "-1", []), ("e4", doc[:26], "z", ".", None, [])], q.rows()

    # Offsets that miss their text fail instead of giving the wrong context
    split([dict(ents[0], offsets=[[1, 2]])]).write_parquet(path)
    try:
        load_bigbio_kb(path, gold)
        raise AssertionError("misaligned offsets not caught")
    except ValueError:
        pass

print("ok")

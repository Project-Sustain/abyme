import json
import pickle
import tempfile
import time
from pathlib import Path

import polars as pl

from abyme.polar_duck.prep.evalsets import FILES, build, resolve

t0 = time.time()
tmp = Path(tempfile.mkdtemp())
(tmp / "g").mkdir()
p = tmp / "p" / "PART_1"
p.mkdir(parents=True)
pl.DataFrame(dict(wikipedia_id=[1, 2, 3], title=["Japan", "Japan national football team", "Asian Cup"], qid=[None, "Q2", "Q3"], text=[""] * 3)).write_parquet(tmp / "entities.parquet")
t2id = {"Japan": 1, "Foo bar": 9}
assert resolve("Japan", t2id) == 1 and resolve("foo_bar", t2id) == 9 and resolve("Nope", t2id) is None  # `_` and first-letter case only
rec = lambda i, m, g, c: json.dumps(dict(id=i, input="", output=[dict(provenance=[dict(title=g)])], meta=dict(left_context="l", mention=m, right_context="r"), candidates=c))
lines = [rec(0, "JAPAN", "Japan national football team", ["Japan", "Unknown title", "Japan national football team"]),
         rec(1, "Asian Cup", "asian_Cup", ["Japan", "Asia_Cup redirect", "Dead redirect"]),
         rec(2, "Zed", "Not in KB", ["Asian Cup"])]  # unresolvable gold stays, with gold null
for fn in FILES.values():
    (tmp / "g" / f"{fn}-kilt.jsonl").write_text("\n".join(lines) + "\n")
ent = lambda t, u: f"ENTITY\ttext:{t}\tnormalName:x\tpredictedType:UNK\tq:true\tqid:Q1\tdocId:1\torigText:{t}\turl:{u}\n"
cand = lambda i, u: f"CANDIDATE\tid:{i}\tinCount:1\toutCount:1\tlinks:{i}\turl:http://en.wikipedia.org/wiki/{u}\tname:x\tnormalName:x\n"
(p / "7").write_text(ent("Japan", "NIL") + cand(99, "Nothing")  # NIL entities are skipped
                     + ent("Japan", "http://en.wikipedia.org/wiki/Japan_national_football_team") + cand(5, "Japan_national_football_team")
                     + cand(6, "Japan") + cand(2, "Renamed_page") + cand(8, "Gone"))  # id 2 is the fallback; id 8 is unresolvable
(p / "8").write_text(ent("Asian Cup", "http://en.wikipedia.org/wiki/Asian_Cup") + cand(3, "Asian_Cup")
                     + ent("Zed", "http://en.wikipedia.org/wiki/Zed") + cand(3, "Asian_Cup"))
(tmp / "r.pkl").write_bytes(pickle.dumps({("en", "Asia Cup redirect"): {"Q9", "Q3", "Q2"}, ("en", "Dead redirect"): {"Q9"}, ("de", "Not in KB"): {"Q1"}}))  # Q9 is not in KILT; lowest wikipedia_id of Q2/Q3 wins; other languages ignored
build(tmp, raw=tmp / "g", pdir=tmp / "p", docs=[7, 8], pkl=tmp / "r.pkl")
for name in FILES:
    df = pl.read_parquet(tmp / "eval" / f"{name}.parquet")
    assert df.columns[:7] == ["id", "dataset", "left", "mention", "right", "gold", "candidates"] and df["dataset"][0] == name, df.columns
    assert df["gold"].to_list() == [2, 3, None] and df["id"][0] == "0"
    assert df["candidates"].to_list() == [[1, 2], [1, 2], [3]]  # unresolved candidate dropped, source order kept, redirect recovered via the pickle
a = pl.read_parquet(tmp / "eval" / "aida.parquet")
assert a["pershina"].to_list() == [[2, 1, 2], [3], [3]], a["pershina"].to_list()
assert "pershina" not in pl.read_parquet(tmp / "eval" / "msnbc.parquet").columns
print("ok", f"{time.time() - t0:.1f}s")

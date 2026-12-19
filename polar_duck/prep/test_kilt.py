import json
import tempfile
import time
from pathlib import Path

import polars as pl

from abyme.polar_duck.prep.kilt import run

t = time.time()
rec = lambda i, title, paras, q: {"wikipedia_id": str(i), "wikipedia_title": title, "text": [title + "\n"] + paras,
                                  **({"wikidata_info": {"wikidata_id": q}} if q else {})}
recs = [
    rec(30, "B", ["BULLET::::- item one\n", "Section::::History.\n", "  Real para.  \n", ""], "Q2"),
    rec(10, "A", ["x" * 1500 + "\n", "y" * 1500 + "\n", "never reached\n"], "Q1"),
    rec(20, "C", ["Section::::Only.\n"], None),
]
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "k.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    df = run(d / "k.jsonl", d / "out/entities.parquet")
    back = pl.read_parquet(d / "out/entities.parquet")
assert back.columns == ["wikipedia_id", "title", "qid", "text"]
assert back.schema["wikipedia_id"] == pl.Int64 and back.schema["qid"] == pl.String
assert back["wikipedia_id"].to_list() == [10, 20, 30]
assert back["qid"].to_list() == ["Q1", None, "Q2"]
assert len(back["text"][0]) == 2000 and back["text"][0].startswith("x" * 1500 + " y")
assert back["text"][1] == ""
assert back["text"][2] == "item one Real para."
assert not back["text"].str.contains("Section::::").any()
print("ok", round(time.time() - t, 2), "s")

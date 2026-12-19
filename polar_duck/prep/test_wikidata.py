import json
from functools import partial
import tempfile
import time
from pathlib import Path

import polars as pl

from abyme.polar_duck.prep.wikidata import run

t = time.time()
json.dumps = partial(json.dumps, separators=(",", ":"))  # the real dump has no spaces
item = lambda q, claims: json.dumps({"type": "item", "id": q, "labels": {"en": {"value": "x" * 300}}, "claims": claims})
prop = lambda p, **kw: json.dumps({"type": "property", "datatype": "string", "id": p, **kw})
lines = [b"[\n",
         (item("Q42", {"P31": [], "P18": [], "P2": [{"rank": "deprecated"}]}) + ",\n").encode(),
         (item("Q99", {"P31": []}) + ",\n").encode(),  # unwanted
         (prop("P31", labels={"en": {"value": "instance of"}}, descriptions={"en": {"value": "type"}}) + ",\n").encode(),
         (prop("P18", labels={"fr": {"value": "image"}}) + ",\n").encode(),  # no English label
         (prop("P2", labels={"en": {"value": "unused"}}) + ",\n").encode(),
         (prop("P9") + ",\n").encode(),  # not used by any kept item
         (item("Q7", {}) + "\n").encode(),  # wanted, no claims, last entity has no comma
         b"]\n"]
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    pl.DataFrame({"qid": ["Q42", None, "Q7", "Q5"]}).write_parquet(d / "e.parquet")
    run(iter(lines), d / "e.parquet", d / "out")
    r, p = pl.read_parquet(d / "out/relations.parquet"), pl.read_parquet(d / "out/properties.parquet")
assert dict(zip(r["qid"], r["pids"].to_list())) == {"Q42": ["P18", "P2", "P31"], "Q7": []}
assert p["pid"].to_list() == ["P2", "P18", "P31"]  # numeric order, P9 dropped
assert p["label"].to_list() == ["unused", None, "instance of"] and p["description"].to_list() == [None, None, "type"]
print("ok", round(time.time() - t, 2), "s")

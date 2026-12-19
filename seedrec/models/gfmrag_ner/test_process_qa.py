# Offline checks for process_qa.py: python -m models.gfmrag_ner.test_process_qa
import json
import tempfile
import pandas as pd
import torch
from omegaconf import OmegaConf
from pathlib import Path

from .process_qa import check_ner_meta, clean, dense_linker, link, merge, ner_one, run_ner

# merge
links = [[["a", 1], ["b", 1], ["c", 1]], [["b", 1], ["d", 1]], [["e", 1]]]
assert merge(links, "round_robin", 4) == (["a", "b", "e", "d"], [0, 1, 2, 1])
assert merge(links, "round_robin", 3) == (["a", "b", "e"], [0, 1, 2])
assert merge(links, "round_robin", 50) == (["a", "b", "e", "d", "c"], [0, 1, 2, 1, 0])
assert merge(links, "top1", 50) == (["a", "b", "e"], [0, 1, 2])
assert merge(links, "round_robin", 50)[0][:3] == merge(links, "top1", 50)[0]
assert merge([], "round_robin", 4) == ([], []) and merge([], "top1", 4) == ([], [])
assert merge([[["a", 1]], [["a", 1], ["z", 1]]], "top1", 50) == (["a"], [0])   # second mention's first candidate is taken

# clean
assert clean(["ted", "", "ted", "z rich"], ["Ted", "!!", "TED", "Zürich"]) == (["ted", "z rich"], ["Ted", "Zürich"])

# surface parsing
class FakeNER:
    def __init__(self, entities, raw): self.out = {"entities": entities, "raw": raw, "thinking": None}
    def extract(self, q): return self.out

row = {"id": "1", "question": "q"}
got = ner_one(FakeNER(["ted", "z rich"], '{"named_entities": ["Ted", "Zürich"]}'), row)
assert got["surface"] == ["Ted", "Zürich"] and got["mentions"] == ["ted", "z rich"] and got["seconds"] >= 0
assert ner_one(FakeNER(["ted"], "no json here"), row)["surface"] == ["ted"]

# run_ner: a failed question is not written, and the next run retries only it
class Flaky:
    def __init__(self, fail): self.fail, self.calls = fail, []
    def extract(self, q):
        self.calls.append(q)
        if self.fail and q == "q2": raise ConnectionError("down")
        return {"entities": [q], "raw": "{}", "thinking": None}

qs = pd.DataFrame({"id": ["1", "2", "3"], "question": ["q1", "q2", "q3"]})
with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "ner.jsonl"
    counts = run_ner(qs, Flaky(True), out, 2)
    assert counts["failed"] == 1
    assert sorted(json.loads(l)["id"] for l in open(out)) == ["1", "3"]
    again = Flaky(False)
    run_ner(qs, again, out, 2)
    assert again.calls == ["q2"]
    assert sorted(json.loads(l)["id"] for l in open(out)) == ["1", "2", "3"]

# check_ner_meta: a cache made with other settings is refused; base_url is not compared
from .process_qa import PROMPT_SOURCE
def mkcfg(**kw):
    ner = {"model": "m", "think": False, "temperature": 0, "num_predict": 512, "base_url": "http://x"}
    return OmegaConf.create({"ner": {**ner, **kw}})
with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "ner.jsonl"
    check_ner_meta(mkcfg(), out)   # no meta file: nothing to check
    Path(f"{out}.meta.json").write_text(json.dumps({"model": "m", "think": False, "temperature": 0, "num_predict": 512,
                                                    "base_url": "http://old", "prompt": PROMPT_SOURCE}))
    check_ner_meta(mkcfg(num_predict=2048), out)   # meta left over but no rows: nothing to protect
    out.write_text("")
    check_ner_meta(mkcfg(), out)
    check_ner_meta(mkcfg(temperature=0.0), out)
    try: check_ner_meta(mkcfg(num_predict=2048), out)
    except SystemExit as e: assert "num_predict: cached 512, config 2048" in str(e.code) and "temperature" not in str(e.code)
    else: raise AssertionError("num_predict change not caught")

# link
rows = [{"id": "1", "mentions": ["ted", "", "z rich"], "surface": ["Ted", "!!", "Zürich"]},
        {"id": "2", "mentions": ["ted"], "surface": ["TED"]},
        {"id": "3", "mentions": [], "surface": []}]
for kind, expect in [("colbert", ["ted", "z rich"]), ("dense", ["TED", "Ted", "Zürich"])]:
    seen = []
    def fake(strings, k): seen.extend(strings); return {s: [(f"id:{s}", 1.0)] for s in strings}
    got = link(rows, fake, kind, 5)
    assert sorted(seen) == sorted(expect), (kind, seen)
    assert [g["id"] for g in got] == ["1", "2", "3"] and got[2] == {"id": "3", "mentions": [], "links": []}
    assert got[0]["mentions"] == ["ted", "z rich"] and len(got[0]["links"]) == 2
assert link(rows[2:], lambda s, k: 1 / 0, "colbert", 5)[0]["links"] == []   # linker not called without strings

# dense_linker
class FakeModel:
    vecs = {"a": [0.0, 1.0], "b": [1.0, 0.0]}
    def encode_query(self, texts, **kw): return torch.tensor([self.vecs[t] for t in texts])
E = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
got = dense_linker(FakeModel(), E, ["x", "y", "z"])(["a", "b"], 2)
assert [e for e, _ in got["a"]] == ["y", "z"] and [e for e, _ in got["b"]] == ["x", "z"]
assert abs(got["a"][0][1] - 1.0) < 1e-6

print("ok")

"""Tests for qualitative.py: Hamming neighbours vs brute-force set computation, nearest entities to boxes vs a naive scan, and the markdown. Prints ok."""
import tempfile
import time
from pathlib import Path

from abyme.polar_duck.test_mine import toy  # noqa: E402  (sets CUDA_VISIBLE_DEVICES before torch is imported)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from abyme.polar_duck import qualitative as q  # noqa: E402
from abyme.polar_duck import train  # noqa: E402
from abyme.polar_duck.duck import PolarBoxes, dist_all, to_polar  # noqa: E402
from abyme.polar_duck.mine import encode_kb, load_trained  # noqa: E402

t0 = time.time()
tmp = Path(tempfile.mkdtemp())
cfg_of = toy(tmp)
cfg = cfg_of("duck")
kb = train.load_kb(cfg)
N = len(kb.n_rels)

# Hamming neighbours == brute force over Python sets (ties by eid), never self
inv = q.inv_index(kb)
R = [set(kb.rel_idx[kb.rel_ptr[e]:kb.rel_ptr[e + 1]].tolist()) for e in range(N)]
for e in (0, 7, 23, 44, N - 1):  # incl. an entity without relations
    top, dist = q.hamming_neighbours(kb, inv, e)
    want = sorted((x for x in range(N) if x != e), key=lambda x: (len(R[e] ^ R[x]), x))[:10]
    assert top.tolist() == want and dist.tolist() == [len(R[e] ^ R[x]) for x in want], e

# nearest entities to boxes == naive polar points + dist_all + topk (chunked, all entities and a subset)
g = torch.Generator().manual_seed(0)
boxes = PolarBoxes(torch.randn(12, 16, generator=g), 9)
vecs = torch.randn(60, 9, generator=g).half()
rids = [3, 0, 11]
d = dist_all(to_polar(vecs.float()), *boxes.corners())[:, rids]
assert torch.equal(q.nearest_entities(vecs, boxes, rids, k=5, chunk=7), d.topk(5, dim=0, largest=False).indices)
sub = [4, 9, 10, 30, 31, 50, 59]
assert torch.equal(q.nearest_entities(vecs, boxes, rids, sub, k=3, chunk=2), torch.tensor(sub)[d[sub].topk(3, dim=0, largest=False).indices])

# markdown: notypes gets Table 5 only (and skips an absent title); duck adds Tables 4/6/7
q.HAMM, q.ENTS, q.RELS = ["red cat", "blue dog", "no such title"], ["red cat", "gold dog"], [f"prop {j}" for j in range(6)]
props = pl.read_parquet(Path(cfg.data) / "properties.parquet").with_row_index("rid")
text = "\n".join(q.main_tables(cfg_of("notypes"), kb, props))
assert "Table 5" in text and "red cat" in text and "no such title" not in text.split("\n")[2] and "Table 7" not in text
tok, model, _, device = load_trained(cfg)
np.save(Path(cfg.run_dir) / "s1" / "entity_vecs.npy", encode_kb(model, tok, kb, cfg.n_e, 8, "cpu", 0).numpy())
text = "\n".join(q.main_tables(cfg, kb, props))
assert all(t in text for t in ("Table 5", "Table 7", "Tables 4 (left)", "Table 4 (right)")) and ("✓" in text or "✗" in text)
print(f"ok ({time.time() - t0:.0f}s)")

'''Plain asserts for concept_boxes.py. Run from abyme/: env -u PYTHONPATH $ROOT/envs/abyme/bin/python -B models/test_concept_boxes.py'''
import math

import torch

from concept_boxes import ConceptBoxes, mean_depth, pick

torch.manual_seed(0)

# 0 -> {1, 2, 3}; 1 -> {4, 5, 6, 8}; 2 -> {6}; 3 -> {7}; 4 -> {8}; 9 is an isolated root.
# 6 has parents 1 and 2 (so 1 and 2 must overlap); 8 has parents 1 and 4 (and is 4's child, so 4 and 8 must overlap).
E = torch.tensor([[1, 2, 3, 4, 5, 6, 6, 7, 8, 8],
                  [0, 0, 0, 1, 1, 1, 2, 3, 1, 4]])
N = 10
P = dict(no_cuda=True, vol_temp=0.1, intersect_temp=0.01, beta=-1.0, sib_draws=4, batch_size=4, epochs=1, lr=0.05,
         loss_weights=dict(nest=1.0, disj=1.0, depth=0.01))

m = ConceptBoxes(P, E, N, d=8)


def draws(c, hops, k=2000):
    return set(m.sample_kin(torch.full((k,), c), hops).tolist())


# Depth averages over parents: 8 sits under 1 (depth 1) and 4 (depth 2)
assert torch.allclose(m.depth, torch.tensor([0, 1, 1, 1, 2, 2, 2, 2, 2.5, 0]))
try:
    mean_depth(torch.tensor([0, 1]), torch.tensor([1, 0]), 2)
    raise AssertionError("cycle not caught")
except ValueError:
    pass

# Self-loops and duplicate edges are dropped, so depth and sampling are unchanged
dup = ConceptBoxes(P, torch.cat([E, torch.tensor([[5, 3], [1, 3]])], 1), N, d=8)
assert torch.equal(dup.edges, m.edges) and torch.equal(dup.depth, m.depth)
try:
    ConceptBoxes(P, torch.tensor([[1], [N]]), N, d=8)
    raise AssertionError("out-of-range edge not caught")
except ValueError:
    pass

# pick: -1 in -> -1 out, roots have no parent, a single neighbour is always drawn
assert pick(m.up_ptr, m.up_idx, torch.tensor([-1, 0, 9, 7])).tolist() == [-1, -1, -1, 3]

# Siblings: self-draws, roots, only children and must-overlap pairs all come back -1
assert draws(4, 1) == {5, 6, -1}          # 8 is 4's child, so dropped
assert draws(1, 1) == {3, -1}             # 2 shares child 6 with 1, so dropped
assert draws(6, 1) == {4, 5, 8, -1}       # via either parent
assert draws(0, 1) == draws(9, 1) == draws(7, 1) == {-1}
# Cousins share a grandparent (siblings included); 8 is still dropped
assert draws(4, 2) == {5, 6, 7, -1}
assert draws(1, 2) == {-1}                # 1 has no grandparent

# The nn.Module train/eval switch works again
m.eval(); assert not m.training
m.train(); assert m.training

# A batch with no edges and no valid siblings still gives a finite loss
loss, parts = m.loss(torch.tensor([0, 9]))
assert torch.isfinite(loss) and parts["nest"] == 0 and parts["disj"] == 0

# L_disj at d=512: identical boxes overlap by their narrowest side and get a gradient; separating them along
# one dimension (sigmoid box weight rows are [z logits | width logits]) zeroes the term
m3 = ConceptBoxes(P, E, N, d=512)
w = m3.boxes.weight
with torch.no_grad():
    w[5] = w[4]
a, b = torch.tensor([4]), torch.tensor([5])
same = m3.compute_sib_disjointness(a, b)
box4 = m3.boxes(a)
assert torch.allclose(same, (box4.Z - box4.z).min(-1).values) and same.item() > 0
same.sum().backward()
assert w.grad[4].abs().sum() > 0 and w.grad[5].abs().sum() > 0
with torch.no_grad():
    w[5, 0] = 20.0                        # box 5's lower corner in dim 0 moves to ~1, past box 4's upper corner
assert m3.compute_sib_disjointness(a, b).item() == 0

# L_depth is per dimension: boxes with the same widths cost the same at any d, and b gets a gradient. Weight 0 gives
# every box the same width, so b = that log-width zeroes a root's term and leaves a depth-1 box beta^2
def depth_loss(d):
    m = ConceptBoxes(P, E, N, d=d)
    with torch.no_grad():
        m.boxes.weight.zero_()
    return m, m.compute_depth_calibration(torch.arange(N))


(_, small), (m4, large) = depth_loss(8), depth_loss(512)
assert torch.allclose(small, large, rtol=1e-4)
large.sum().backward()
assert m4.b.grad.abs() > 0
with torch.no_grad():
    m4.b.fill_(-large[0].sqrt())          # b starts at 0, so a root's term is its log-width squared
fitted = m4.compute_depth_calibration(torch.tensor([0, 1]))
assert torch.allclose(fitted, torch.tensor([0, P["beta"] ** 2]), atol=1e-5)

# The training loop of scripts/train.py, inline: each epoch's batches cover every concept and the loss falls
m2 = ConceptBoxes(P, E, N, d=8)
opt = torch.optim.Adam(m2.parameters(), lr=P["lr"])
hist = []
for _ in range(200):
    batches = torch.randperm(N).split(P["batch_size"])
    assert torch.equal(torch.cat(batches).sort().values, torch.arange(N))
    total = 0.0
    for ids in batches:
        loss, _ = m2.loss(ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total += loss.item()
    hist.append(total / len(batches))
assert all(math.isfinite(h) for h in hist)
assert hist[-1] < 0.5 * hist[0], (hist[0], hist[-1])

print("ok")

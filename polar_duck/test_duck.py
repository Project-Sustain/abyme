import math

import torch

from abyme.polar_duck.duck import (CartesianBoxes, PolarBoxes, StdPolarBoxes, box_dist, dist_all, duck_rows, ed_loss, to_polar)

torch.manual_seed(0)

# 1. to_polar
x = torch.randn(32, 16, dtype=torch.float64)
x[:, -1] = x[:, -1].abs()
phi = to_polar(x)
assert phi.shape == (32, 15) and (phi >= 0).all() and (phi <= math.pi).all()
sin_cum = torch.cumprod(torch.sin(phi), -1)
rebuilt = torch.cat([torch.cos(phi[:, :1]),
                     sin_cum[:, :-1] * torch.cos(phi[:, 1:]),
                     sin_cum[:, -1:]], -1)
assert torch.allclose(rebuilt, x / x.norm(dim=-1, keepdim=True), atol=1e-6)
norm_tail = torch.flip(torch.cumsum(torch.flip(x * x, [-1]), -1), [-1]).sqrt()[:, :-1]
assert torch.allclose(phi, torch.arccos(x[:, :-1] / norm_tail), atol=1e-6)
e1 = torch.zeros(1, 16)
e1[0, 0] = 1.0
neg = torch.zeros(1, 16)
neg[0, 0] = -3.0
neg[0, 5] = 1.5
for v in (e1, neg, torch.tensor([[-2.0] + [0.0] * 15])):
    v = v.clone().requires_grad_()
    to_polar(v).sum().backward()
    assert torch.isfinite(v.grad).all()

# 2. box_dist 1-D
for c, w in [(0.5, 0.2), (1.0, 1.0), (2.0, 3.0)]:
    lo, hi = torch.tensor([c - w / 2]), torch.tensor([c + w / 2])
    f = lambda p: box_dist(torch.tensor([p]), lo, hi).item()
    for s in (-1, 1):
        assert abs(f(c + s * (w / 2 - 1e-7)) - f(c + s * (w / 2 + 1e-7))) < 1e-5
    assert f(c) == 0
    edge = f(c + w / 2)
    assert abs(edge - w / (2 * (w + 1))) < 1e-6
    ins = [f(c + t * w / 2) for t in (0.1, 0.5, 0.9)]
    assert ins == sorted(ins) and ins[-1] <= edge + 1e-7
    out = [f(c + w / 2 + t) for t in (0.01, 0.1, 1.0)]
    assert out[0] > edge and out == sorted(out)
# box [0,1]: p=2 -> 1.5*2 - kappa, kappa = .5*(1 - .5 + 1) = .75 -> 2.25; p=.75 inside -> .25/2
assert abs(box_dist(torch.tensor([2.0]), torch.tensor([0.0]), torch.tensor([1.0])).item() - 2.25) < 1e-6
assert abs(box_dist(torch.tensor([0.75]), torch.tensor([0.0]), torch.tensor([1.0])).item() - 0.125) < 1e-6

# 3. corners
rel = torch.randn(50, 8) * 3
pb = PolarBoxes(rel, d=12)
lo, hi = pb.corners()
assert lo.shape == (50, 11) and pb.dim == 11
assert (lo >= 0).all() and (lo <= math.pi).all() and (hi > lo).all()
ok = lo <= math.pi - 0.1
assert ((hi - lo)[ok] >= 0.1 - 1e-6).all() and (hi <= math.pi + 1e-6).all()
cb = CartesianBoxes(rel, d=12)
lo, hi = cb.corners()
assert lo.shape == (50, 12) and cb.dim == 12 and ((hi - lo) >= 0.1 - 1e-6).all()

# 4. dist_all chunked
p, lo, hi = torch.randn(5, 7), torch.randn(10, 7), torch.randn(10, 7).abs() + torch.randn(10, 7)
hi = lo + hi.abs() + 0.1
assert torch.allclose(dist_all(p, lo, hi, chunk=3), box_dist(p[:, None], lo[None], hi[None]), atol=1e-6)

# 5. duck_rows
R, N, D = 20, 6, 4
lo = torch.randn(R, D)
hi = lo + torch.rand(R, D) + 0.3
pos_row = torch.tensor([0, 0, 1, 2, 2, 2, 3, 4])  # row 5 has no positives
pos_rid = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
pts = torch.randn(N, D)
g = torch.Generator().manual_seed(0)
loss, used = duck_rows(pts, pos_row, pos_rid, lo, hi, k=200, alpha=0.5, gamma=2.0, generator=g)
assert loss.shape == (N,) and loss[5] == 0 and (loss[:5] > 0).all()
for _ in range(3):  # sampled negatives never hit a row's positives
    g = torch.Generator().manual_seed(_)
    logits = -0.5 * dist_all(pts, lo, hi)
    logits[pos_row, pos_rid] = -torch.inf
    s = torch.multinomial(torch.softmax(logits, -1), 500, replacement=True, generator=g)
    assert not torch.isin(s[pos_row[0]], pos_rid[pos_row == 0]).any()
    for r in range(5):
        assert not torch.isin(s[r], pos_rid[pos_row == r]).any()
assert torch.isin(pos_rid, used).all()

pts = torch.randn(N, D).requires_grad_()
opt = torch.optim.Adam([pts], lr=0.05)
inside = lambda: ((pts[pos_row] >= lo[pos_rid]) & (pts[pos_row] <= hi[pos_rid])).all(-1).float().mean().item()
l0, in0 = None, inside()
for i in range(200):
    l, _ = duck_rows(pts, pos_row, pos_rid, lo, hi, k=8, alpha=0.5, gamma=0.2)
    l = l[:5].mean()
    l0 = l.item() if l0 is None else l0
    opt.zero_grad(); l.backward(); opt.step()
assert l.item() < l0 and inside() > in0, (l0, l.item(), in0, inside())

# 7. StdPolarBoxes: eval uses the running stats, which are saved; standardising widens the angle spread of anisotropic vectors
sb = StdPolarBoxes(rel, d=12)
assert "norm.running_mean" in sb.state_dict() and "norm.running_var" in sb.state_dict() and "norm.weight" not in sb.state_dict()
aniso = torch.randn(256, 12) * 0.1 + 0.0
aniso[:, 3] += 30.0  # one huge shared coordinate
sb.train()
spread_std = sb.points(aniso).std(0)
assert (spread_std[:3] > 5 * to_polar(aniso).std(0)[:3]).all(), (spread_std, to_polar(aniso).std(0))
sb.eval()
assert torch.allclose(sb.points(aniso), to_polar((aniso - sb.norm.running_mean) / torch.sqrt(sb.norm.running_var + sb.norm.eps)), atol=1e-6)
assert sb.points(aniso[:1]).shape == (1, 11)  # single rows work in eval (qualitative.py)
sb.load_state_dict(StdPolarBoxes(rel, d=12).state_dict())  # strict round trip

# 8. whole-box distance (paper 3.2 literal): inside formula iff inside in ALL dims, else the outside formula in every dim
lo8, hi8 = torch.zeros(1, 3), torch.ones(1, 3)
inn, out = torch.tensor([[0.5, 0.25, 0.75]]), torch.tensor([[0.5, 0.25, 2.0]])  # box [0,1]^3: w=1, kappa=.75
assert torch.allclose(box_dist(inn, lo8, hi8, True), box_dist(inn, lo8, hi8))  # inside in every dim: same as the per-dim path
a = (out - 0.5).abs()
assert torch.allclose(box_dist(out, lo8, hi8, True), (a * 2 - 0.75).norm(dim=-1))  # outside in one dim: outside formula in all dims
assert not torch.allclose(box_dist(out, lo8, hi8, True), box_dist(out, lo8, hi8))
pp, ll = torch.randn(5, 7), torch.randn(10, 7)
hh = ll + torch.rand(10, 7) + 0.1
assert torch.equal(box_dist(pp[:, None], ll[None], hh[None], False), box_dist(pp[:, None], ll[None], hh[None]))  # default path untouched
assert torch.allclose(dist_all(pp, ll, hh, chunk=3, whole=True), box_dist(pp[:, None], ll[None], hh[None], True))
l8, _ = duck_rows(torch.randn(N, D), pos_row, pos_rid, lo, hi, k=8, alpha=0.5, gamma=2.0, whole=True)
assert l8.shape == (N,) and torch.isfinite(l8).all()

# 6. ed_loss
m, e, pos = torch.randn(4, 6), torch.randn(5, 6), torch.tensor([0, 2, 4, 1])
ls = torch.log_softmax(m @ e.T, -1)
assert abs(ed_loss(m, e, pos).item() + ls[torch.arange(4), pos].mean().item()) < 1e-6
print("ok")

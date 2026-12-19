import math

import torch
import torch.nn.functional as F
from torch import nn


def to_polar(x):
    """(N, d) -> (N, d-1) angles. atan2(||x_{i+1:}||, x_i) equals the paper's arccos(x_i/||x_{i:}||) (App. C eqs 5-9)
    but keeps gradients finite at x_i = +-||x_{i:}||."""
    tail = torch.flip(torch.cumsum(torch.flip(x * x, [-1]), -1), [-1])[..., 1:]  # sum_{j>i} x_j^2
    return torch.atan2(torch.sqrt(tail + 1e-12), x[..., :-1])


def _ffn(d_r, out):
    return nn.Sequential(nn.Linear(d_r, d_r), nn.ReLU(), nn.Linear(d_r, out))


class PolarBoxes(nn.Module):
    """Boxes in polar coordinates, paper 4.2."""

    def __init__(self, rel, d, delta_min=0.1):
        super().__init__()
        self.register_buffer("rel", rel.float())
        self.dim, self.delta_min = d - 1, delta_min
        self.ffn_lo, self.ffn_hi = _ffn(rel.shape[1], self.dim), _ffn(rel.shape[1], self.dim)

    def corners(self):
        lo = torch.sigmoid(self.ffn_lo(self.rel)) * math.pi
        return lo, lo + self.delta_min + torch.sigmoid(self.ffn_hi(self.rel)) * (math.pi - lo - self.delta_min)

    @staticmethod
    def points(x):
        return to_polar(x)


class StdPolarBoxes(PolarBoxes):
    """Polar boxes on standardised vectors: duck-probe (agents/scratch/duck-probe/results.md): entity vectors are anisotropic (5 coords hold 97% of the energy), so raw angles are all ~pi/2.
    Entity and mention rows share the running stats; the ED dot product never sees this."""

    def __init__(self, rel, d, delta_min=0.1):
        super().__init__(rel, d, delta_min)
        self.norm = nn.BatchNorm1d(d, affine=False)

    def points(self, x):
        return to_polar(self.norm(x))


class CartesianBoxes(nn.Module):
    """Cartesian ablation, paper 5.3 eqs 3-4."""

    def __init__(self, rel, d, delta_min=0.1):
        super().__init__()
        self.register_buffer("rel", rel.float())
        self.dim, self.delta_min = d, delta_min
        self.ffn_lo, self.ffn_hi = _ffn(rel.shape[1], d), _ffn(rel.shape[1], d)

    def corners(self):
        lo = self.ffn_lo(self.rel)
        return lo, lo + F.relu(self.ffn_hi(self.rel)) + self.delta_min

    @staticmethod
    def points(x):
        return x


def box_dist(p, lo, hi, whole=False):
    """BoxE distance (Abboud et al. 2020; paper 3.2), piecewise per dimension, then L2 over the last dim.
    whole=True: the literal reading of 3.2 -- the inside formula only if the point is inside in ALL dims, else the outside formula in all dims."""
    c, w = (lo + hi) / 2, hi - lo
    kappa = w / 2 * (w - 1 / (w + 1) + 1)
    a = (p - c).abs()
    inside = a <= w / 2
    if whole:
        inside = inside.all(-1, keepdim=True)
    return torch.linalg.vector_norm(torch.where(inside, a / (w + 1), a * (w + 1) - kappa), dim=-1)


@torch.no_grad()
def dist_all(points, lo, hi, chunk=1024, whole=False):
    """(N, D) x (R, D) -> (N, R), chunked over R to bound memory."""
    return torch.cat([box_dist(points[:, None], lo[None, i:i + chunk], hi[None, i:i + chunk], whole)
                      for i in range(0, lo.shape[0], chunk)], 1)


def duck_rows(points, pos_row, pos_rid, lo, hi, k, alpha, gamma, generator=None, whole=False):
    """Per-row Duck loss (paper 3.2 eqs 1-2, 4.3). Returns (row_loss (N,), used_rids)."""
    N = points.shape[0]
    cnt = torch.bincount(pos_row, minlength=N)
    d_pos = box_dist(points[pos_row], lo[pos_rid], hi[pos_rid], whole)
    pos = torch.zeros(N, device=points.device, dtype=points.dtype).index_add(0, pos_row, -F.logsigmoid(gamma - d_pos))
    pos = pos / cnt.clamp(min=1)
    logits = -alpha * dist_all(points.detach(), lo.detach(), hi.detach(), whole=whole)
    logits[pos_row, pos_rid] = -torch.inf  # negatives come from R \ R(e)
    rids = torch.multinomial(torch.softmax(logits, -1), k, replacement=True, generator=generator)
    neg = -F.logsigmoid(box_dist(points[:, None], lo[rids], hi[rids], whole) - gamma).mean(1)
    return (pos + neg) * (cnt > 0), torch.unique(torch.cat([pos_rid, rids.flatten()]))


def box_l2(lo, hi, rids):
    """Width regulariser, paper 3.2: (1/D) E_r[delta^T delta] over the given relations."""
    w = (hi - lo)[rids]
    return (w * w).sum(-1).mean() / lo.shape[-1]


def ed_loss(m, e, pos):
    """Paper 2: cross-entropy over dot products; the other entities in the batch are the negatives."""
    return F.cross_entropy(m @ e.T, pos)

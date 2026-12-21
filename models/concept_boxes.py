import math

import torch
import torch.nn as nn
from box_embeddings.parameterizations.box_tensor import BoxFactory
from box_embeddings.modules.embedding import BoxEmbedding
from box_embeddings.modules.volume import bessel_volume_approx
from tqdm import tqdm


def csr(src, dst, n):
    '''Compressed rows: the neighbours of node i are idx[ptr[i]:ptr[i+1]].'''
    order = torch.argsort(src, stable=True)
    ptr = torch.zeros(n + 1, dtype=torch.long, device=src.device)
    ptr[1:] = torch.bincount(src, minlength=n).cumsum(0)
    return ptr, dst[order]


def pick(ptr, idx, rows):
    '''One uniformly drawn neighbour per row; -1 where the row is -1 or has no neighbours.'''
    r = rows.clamp(min=0)
    start, deg = ptr[r], ptr[r + 1] - ptr[r]
    off = (torch.rand(r.shape, device=r.device) * deg).long()
    hit = (rows >= 0) & (deg > 0)
    return torch.where(hit, idx[torch.where(hit, start + off, 0)], -1)


def mean_depth(child, parent, n):
    '''
    depth(root) = 0 and depth(c) = 1 + the mean depth of c's parents: the expected length of a walk from c up to a
    root that picks each parent uniformly, which averages over c's paths in the polyhierarchy.
    '''
    n_par = torch.bincount(child, minlength=n)
    depth = torch.zeros(n, device=child.device)
    done = n_par == 0
    while not done.all():
        waiting = torch.bincount(child[~done[parent]], minlength=n)  # parents of each node not yet done
        ready = ~done & (waiting == 0)
        if not ready.any():
            raise ValueError("the hierarchy has a cycle")
        total = torch.bincount(child, weights=depth[parent], minlength=n).to(depth.dtype)
        depth = torch.where(ready, 1 + total / n_par.clamp(min=1), depth)
        done |= ready
    return depth


def overlap_keys(ptr, idx, n):
    '''
    Sorted keys a*n + b of ordered pairs whose boxes must intersect, so L_disj must not push them apart:
    a child and its parent (both ways), and two parents of the same child. ptr, idx is the child -> parents CSR.
    
    TODO: This is a bit of a shortcut, since we're checking on one hop only, so pairs sharing a deeper descendant still pass; 
          Maybe add an ancestor closure?
    '''
    deg = ptr[1:] - ptr[:-1]
    x = torch.repeat_interleave(torch.arange(n, device=ptr.device), deg)  # the child of each entry of idx
    keys = [x * n + idx, idx * n + x]
    for o in range(int(deg.max())):
        other = idx[(ptr[x] + o).clamp(max=len(idx) - 1)]
        keys.append((idx * n + other)[(deg[x] > o) & (other != idx)])
    return torch.unique(torch.cat(keys))


class ConceptBoxes(nn.Module):
    '''
    Randomly initialized Gumbel Boxes in Euclidean space
    First step before incorporating query heads and entity linking
    '''

    def __init__(self, params, edges, n, d=512):
        '''edges: LongTensor [2, E] of (child, parent) concept ids, each in [0, n).'''
        super().__init__()
        if edges.numel() and (edges.min() < 0 or edges.max() >= n):
            raise ValueError(f"edge ids must lie in [0, {n})")

        self.params = params
        self.n = n
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and not params["no_cuda"] else "cpu"
        )

        self.boxes = BoxEmbedding(
            num_embeddings=n,
            embedding_dim=d,
            box_factory=BoxFactory("sigmoid_from_vector")
        )
        self.vol_temp = params["vol_temp"]
        self.intersect_temp = params["intersect_temp"]

        # Self-loops and duplicate edges would skew depth and the sampling weights
        edges = torch.unique(edges[:, edges[0] != edges[1]], dim=1)
        child, parent = edges
        up_ptr, up_idx = csr(child, parent, n)
        down_ptr, down_idx = csr(parent, child, n)

        # Derived from edges, so rebuilt on load rather than saved
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("up_ptr", up_ptr, persistent=False)
        self.register_buffer("up_idx", up_idx, persistent=False)
        self.register_buffer("down_ptr", down_ptr, persistent=False)
        self.register_buffer("down_idx", down_idx, persistent=False)
        self.register_buffer("depth", mean_depth(child, parent, n), persistent=False)
        self.register_buffer("overlap", overlap_keys(up_ptr, up_idx, n), persistent=False)
        self.to(self.device)

    def sample_kin(self, c, hops):
        '''
        One relative per entry of c: up `hops` levels and back down, so hops=1 gives siblings and hops=2 cousins
        (anything sharing a grandparent, siblings included). -1 marks a draw to drop: c has no ancestor that far up,
        the walk came back to c, or the pair must overlap (overlap_keys).

        TODO: Do we want to keep sampling to a single selection per entry? This behavior favors siblings under small, specific parents,
              since a parent with only two children can only sample that one sibling, versus a parent that is a hub, which may have thousands of children.
        '''
        s = c
        for _ in range(hops):
            s = pick(self.up_ptr, self.up_idx, s)
        for _ in range(hops):
            s = pick(self.down_ptr, self.down_idx, s)
        bad = (s == c) | torch.isin(c * self.n + s, self.overlap)
        return torch.where(bad, -1, s)

    def compute_containment(self, child_ids: torch.Tensor, parent_ids: torch.Tensor):
        '''
        A measure of each box's containment within the bounds of its parent

        L_nest =∑︁(𝑐,𝑝): 𝑐 ≺ 𝑝 ∥[l𝑝 − l𝑐 ]_+∥_1 + ∥[u𝑐 − u𝑝 ]_+∥_1 (containment)
        '''
        box_child = self.boxes(child_ids)
        box_parent = self.boxes(parent_ids)

        return (torch.relu(box_parent.z - box_child.z) +
                torch.relu(box_child.Z - box_parent.Z)).sum(-1)

    def compute_sib_disjointness(self, box_ids, sib_ids):
        '''
        A measure of each box's disjointness with its siblings (i.e. concepts that share the same ancestor as a given box)

        L_disj =∑︁(𝑐,𝑐′) ∈ S Vol(︁Box(𝑐) ∩ Box(𝑐′))︁

        Departs from the README: each term is the pair's smallest per-dimension overlap,
        [min_i (min(u_𝑐, u_𝑐′) − max(l_𝑐, l_𝑐′))_i]_+, not a volume. It is 0 exactly when the boxes are separated along
        at least one dimension, which is what point-in-box membership needs, and its gradient doesn't shrink with d.
        Soft volumes fail at d=512 (measured 2026-12-20): Vol(∩) underflows to 0 even for identical boxes, and
        Vol(∩)/min Vol scores a pair separated along one dimension (e^-33) above a pair overlapping 50% in every
        dimension (e^-255).

        S here is sampled, not enumerated: k sibling draws per concept, minus pairs that must overlap because they
        share a child or are parent and child (sample_kin). The README TODO on marked-disjoint siblings stays open.
        '''
        box_concept = self.boxes(box_ids)
        box_sib = self.boxes(sib_ids)

        overlap = torch.minimum(box_concept.Z, box_sib.Z) - torch.maximum(box_concept.z, box_sib.z)
        return torch.relu(overlap).min(-1).values

    def compute_depth_calibration(self, box_ids):
        '''
        A tamping factor on the box's volume based on its hierarchical depth in the given taxonomy - Broader concepts should have larger boxes
        depth(c) is mean_depth: 0 at roots, growing downward, so beta < 0 shrinks deeper boxes.
        TODO: Touch base on the 𝑏 term? Does this just serve as a normalization factor dictating the max size of any box?

        L_depth = ∑︁𝑐 (︁log Vol(Box(𝑐)) − 𝛽 depth(𝑐) − 𝑏)︁^2 (depth calibration)
        '''
        box_concept = self.boxes(box_ids)
        box_vol = bessel_volume_approx(box_concept, volume_temperature=self.vol_temp, intersection_temperature=self.intersect_temp, log_scale=True)

        return (box_vol - self.params["beta"] * self.depth[box_ids]) ** 2

    def loss(self, ids):
        '''
        Weighted loss for one batch of concept ids, and its unweighted parts. Each README sum is divided by its
        number of terms, so batch size doesn't rescale the loss weights; an empty term counts as 0.
        L_nest covers every (c, p) edge whose child is in the batch, so an epoch visits each edge once.
        '''
        in_batch = torch.zeros(self.n, dtype=torch.bool, device=ids.device)
        in_batch[ids] = True
        child, parent = self.edges[:, in_batch[self.edges[0]]]

        # Oversample: about a quarter of sibling draws come back -1 (roots, only children, must-overlap pairs)
        c = ids.repeat_interleave(self.params["sib_draws"])
        sib = self.sample_kin(c, hops=1)
        keep = sib >= 0

        parts = {
            "nest": self.compute_containment(child, parent),
            "disj": self.compute_sib_disjointness(c[keep], sib[keep]),
            "depth": self.compute_depth_calibration(ids),
        }
        parts = {k: v.sum() / max(v.numel(), 1) for k, v in parts.items()}
        lw = self.params["loss_weights"]
        return sum(lw[k] * v for k, v in parts.items()), parts

    def fit(self):
        '''Trains on every concept once per epoch and returns each epoch's mean loss.'''
        B = self.params["batch_size"]
        optimizer = torch.optim.Adam(self.parameters(), lr=self.params["lr"])
        history = []
        for epoch in tqdm(range(self.params["epochs"]), desc="Epoch"):
            perm = torch.randperm(self.n, device=self.device)  # random index ordering
            total = torch.zeros((), device=self.device)
            for start in tqdm(range(0, self.n, B), desc="Batch", leave=False):
                loss, _ = self.loss(perm[start:start + B])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach()
            history.append(total.item() / math.ceil(self.n / B))
        return history

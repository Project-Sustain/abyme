'''
Trains the configured concept-box model on an ontology hierarchy and scores hierarchy reconstruction.
Run from the repo root: python -m scripts.train [overrides], e.g. ontology=yago model.epochs=10
'''
import json
import random
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from data.ontology import load_hierarchy

QUERIES = 64       # eval concepts scored at once
CHUNK = 2 ** 26    # elements in each [queries, candidates, dims] temporary of scores(): 256 MB in float32


def scores(z, Z, q, eps):
    '''
    s(c, p) = sum_d log(clamp(overlap_d, eps) / width_c_d) for each c in q against every concept p: [len(q), n].
    It is log Vol(c ∩ p) / Vol(c) for hard boxes, with each dimension floored at eps, so 0 iff Box(c) ⊆ Box(p).
    '''
    zc, Zc = z[q, None], Z[q, None]
    wc = (Zc - zc).clamp(min=eps)  # clamped too, so a collapsed dimension gives eps/eps, not a division by 0
    # shortcut: unfused elementwise ops make this memory-bound (~30 s for 1000 MeSH concepts at d=512); fuse it
    # (e.g. torch.compile) if evals get larger or more frequent
    K = max(1, CHUNK // (len(q) * z.shape[1]))
    out = []
    for s in range(0, len(z), K):
        ov = torch.minimum(Zc, Z[s:s + K]) - torch.maximum(zc, z[s:s + K])
        out.append(ov.clamp_(min=eps).div_(wc).log_().sum(-1))
    return torch.cat(out, 1)


def ancestors(ptr, idx, c):
    '''Every transitive ancestor of c, walking the child -> parents CSR (ptr, idx as lists).'''
    seen, todo = set(), [c]
    while todo:
        x = todo.pop()
        new = set(idx[ptr[x]:ptr[x + 1]]) - seen
        seen |= new
        todo += new
    return seen


@torch.no_grad()
def evaluate(model, ids, k, eps):
    '''
    Hierarchy reconstruction on the non-root concepts ids: each c ranks every other concept p by scores(), ties
    going to the smaller box (the tighter container). Ancestor mAP takes all of c's transitive ancestors as
    positives. Parent MRR and Hits@k are filtered: c's other ancestors leave the ranking, so a parent competes only
    with non-ancestors, and c counts its best-ranked parent. Each metric is reported over all of ids and over the
    leaf and inner (non-leaf) concepts separately.

    The model trains on every edge, so this measures how faithfully the boxes encode the hierarchy, not
    generalization: boxes are free per-concept parameters, and with MeSH's tree numbers nearly every concept has a
    single parent, so holding its edge out would leave nothing in training to place it. Held-out edge prediction
    returns once boxes are computed from text encoders.
    '''
    n = model.n
    b = model.boxes(torch.arange(n, device=model.device))
    z, Z = b.z, b.Z
    # A stable sort of s over candidates presorted by log-volume breaks ties toward the tighter box
    by_vol = (Z - z).clamp(min=eps).log().sum(-1).argsort()
    ptr, idx = model.up_ptr.tolist(), model.up_idx.tolist()
    ap, best = [], []
    for q in ids.to(model.device).split(QUERIES):
        s = scores(z, Z, q, eps)
        s[torch.arange(len(q)), q] = -torch.inf  # c doesn't rank itself
        order = by_vol[s[:, by_vol].argsort(dim=1, descending=True, stable=True)]
        rank = torch.empty_like(order).scatter_(1, order, torch.arange(1, n + 1, device=order.device).expand_as(order))
        for row, c in zip(rank, q.tolist()):
            anc = sorted(ancestors(ptr, idx, c))
            parents = set(idx[ptr[c]:ptr[c + 1]])
            ranked = sorted(zip(row[anc].tolist(), (a in parents for a in anc)))
            ap.append(sum(i / r for i, (r, _) in enumerate(ranked, 1)) / len(ranked))
            # i - 1 ancestors rank above the i-th, so its filtered rank is r - (i - 1)
            best.append(min(r - i + 1 for i, (r, is_parent) in enumerate(ranked, 1) if is_parent))
    ap, best = torch.tensor(ap), torch.tensor(best, dtype=torch.float)
    leaf = (model.down_ptr[ids + 1] == model.down_ptr[ids]).cpu()
    out = {}
    for name, m in {"": torch.ones_like(leaf), "_leaf": leaf, "_inner": ~leaf}.items():
        if m.any():
            out[f"eval/map{name}"] = ap[m].mean().item()
            out[f"eval/mrr{name}"] = (1 / best[m]).mean().item()
            out.update({f"eval/hits@{kk}{name}": (best[m] <= kk).float().mean().item() for kk in k})
    return out


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    out = Path(HydraConfig.get().runtime.output_dir)

    edges, concepts = load_hierarchy(cfg.ontology, cfg.data_root)
    n = len(concepts)
    model = hydra.utils.get_class(cfg.model._target_)(OmegaConf.to_container(cfg.model, resolve=True), edges, n,
                                                      d=cfg.model.d)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.model.lr)
    non_root = (model.up_ptr[1:] > model.up_ptr[:-1]).nonzero().squeeze(1).cpu()
    g = torch.Generator().manual_seed(0) # Want to keep evaluated concepts the same across runs for consistency, so this is set to a constant
    eval_ids = non_root[torch.randperm(len(non_root), generator=g)[:cfg.eval.n_concepts]].sort().values

    run = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, group=cfg.wandb.group,
                     mode=cfg.wandb.mode, dir=out, config=OmegaConf.to_container(cfg, resolve=True))
    run.define_metric("loss/*", summary="min")
    run.define_metric("eval/*", summary="max")

    B, epochs = cfg.model.batch_size, cfg.model.epochs
    best = row = None
    for epoch in range(1, epochs + 1):
        t = time.time()
        batches = torch.randperm(n, device=model.device).split(B)
        total = {}
        for ids in batches:
            loss, parts = model.loss(ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for name, v in {"total": loss, **parts}.items():
                total[name] = total.get(name, 0) + v.detach()
        row = {"epoch": epoch, **{f"loss/{name}": v.item() / len(batches) for name, v in total.items()}}
        row["time/epoch"] = time.time() - t
        if epoch % cfg.eval.every == 0 or epoch == epochs:
            t = time.time()
            row.update(evaluate(model, eval_ids, cfg.eval.k, cfg.eval.eps))
            row["time/eval"] = time.time() - t
            # Not by mAP: ranking concepts by descendant count alone, ignoring c, scores mAP 0.27 on YAGO but MRR 0.008
            if best is None or row["eval/mrr"] > best["eval/mrr"]:
                best = row
                torch.save(model.state_dict(), out / "best.pt")
        run.log(row, step=epoch)
        print(json.dumps(row), flush=True)  # SLURM logs are files, where stdout is block-buffered

    torch.save(model.state_dict(), out / "final.pt")
    # Offline runs only fill run.summary on `wandb sync`, so best and final also go to metrics.json
    metrics = {"best": best, "final": row}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("best:", json.dumps(best), "\nfinal:", json.dumps(row), f"\nrun dir: {out}")
    run.finish()


if __name__ == "__main__":
    main()

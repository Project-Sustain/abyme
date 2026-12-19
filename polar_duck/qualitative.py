"""Qualitative tables: box <-> entity (paper Tables 4, 6, 7; needs entity_vecs.npy + the duck box module) and the Wikidata
relation-set Hamming neighbours (App. A Table 5; needs no model, so it also runs with arm=notypes).
CLI (from fturner/): python -m abyme.polar_duck.qualitative arm=duck stage=s3   (after: mine/eval with save_vecs=true)"""
from pathlib import Path

import hydra
import numpy as np
import polars as pl
import torch
from omegaconf import DictConfig

from abyme.polar_duck import train
from abyme.polar_duck.duck import box_dist, dist_all
from abyme.polar_duck.mine import load_trained

RELS = ["flag", "sport", "director", "member of political party", "member of sports team", "cast member"]
ENTS = ["Italy", "Italy national football team", "Fantastic Beasts and Where to Find Them (film)"]
HAMM = ["Italy", "London", "Rome", "Alan Turing", "Ada Lovelace"]


def inv_index(kb):
    """rid -> eids inverted index of the relation CSR: (ptr (R+1,), owners) with owners[ptr[r]:ptr[r+1]] = eids having r."""
    own = np.repeat(np.arange(len(kb.n_rels)), kb.n_rels)[np.argsort(kb.rel_idx, kind="stable")]
    return np.concatenate([[0], np.cumsum(np.bincount(kb.rel_idx))]), own


def hamming_neighbours(kb, inv, e, k=10):
    """The k entities (not e) minimising |R(e) symmetric-difference R(e')| = |R|+|R'|-2|R & R'| (App. A); ties by eid."""
    ptr, own = inv
    r = kb.rel_idx[kb.rel_ptr[e]:kb.rel_ptr[e + 1]]
    inter = np.bincount(np.concatenate([own[ptr[x]:ptr[x + 1]] for x in r] or [np.zeros(0, int)]), minlength=len(kb.n_rels))
    d = kb.n_rels + len(r) - 2 * inter
    d[e] = np.iinfo(d.dtype).max
    top = np.argsort(d, kind="stable")[:k]
    return top, d[top]


@torch.no_grad()
def nearest_entities(vecs, boxes, rids, eids=None, k=10, chunk=20_000, whole=False):
    """(k, len(rids)) eids closest to each relation's box by box_dist over the polar points of the entity vectors, over all
    entities (or just `eids`), chunked over entities."""
    dev = next(boxes.buffers()).device
    lo, hi = (x[rids] for x in boxes.corners())
    ids = torch.arange(len(vecs)) if eids is None else torch.as_tensor(eids)
    bd, bi = None, None
    for a in range(0, len(ids), chunk):
        c = ids[a:a + chunk]
        d = box_dist(boxes.points(vecs[c].to(dev).float())[:, None], lo[None], hi[None], whole)  # (chunk, R)
        d, i = d.topk(min(k, len(c)), dim=0, largest=False)
        d, i = d.cpu(), c[i.cpu()]
        if bd is not None:
            d, i = torch.cat([bd, d]), torch.cat([bi, i])
            d, p = d.topk(min(k, len(d)), dim=0, largest=False)
            i = i.gather(0, p)
        bd, bi = d, i
    return bi


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def eid_of(kb, name):
    """Exact title match, first hit; None (and a warning) when the title is absent."""
    hit = (kb.titles == name).arg_true()
    if not len(hit):
        print(f"WARNING: no entity titled {name!r}, skipped")
    return int(hit[0]) if len(hit) else None


def main_tables(cfg, kb, props):
    """Markdown for Tables 5 (relation-set neighbours) always; Tables 4/6/7 when the arm has boxes."""
    t = lambda e: kb.titles[int(e)]
    out, inv = [], inv_index(kb)
    out.append("## Table 5: entities with the most similar Wikidata relation set (|R(e1) sym-diff R(e2)|)\n")
    found = {n: eid_of(kb, n) for n in HAMM}
    cols = [hamming_neighbours(kb, inv, e)[0] for e in found.values() if e is not None]
    out.append(md([n for n, e in found.items() if e is not None], [[t(c[i]) for c in cols] for i in range(10)]))
    if not cfg.arm.boxes:
        return out
    tok, model, boxes, device = load_trained(cfg)
    vecs = torch.from_numpy(np.load(Path(cfg.run_dir) / cfg.stage.name / "entity_vecs.npy"))
    has = lambda e, r: bool((kb.rel_idx[kb.rel_ptr[e]:kb.rel_ptr[e + 1]] == r).any())
    rids = [int(props.filter(pl.col("label") == n)["rid"][0]) for n in RELS]
    dev = pl.read_parquet(Path(cfg.data) / "eval" / "aida_dev.parquet")["gold"].drop_nulls().unique()
    dev = sorted({kb.wid2eid[w] for w in dev if w in kb.wid2eid})
    for title, eids in [("Tables 4 (left) / 6: closest entities to each box, whole KB", None), ("Table 7: closest entities to each box, AIDA-dev gold entities", dev)]:
        near = nearest_entities(vecs, boxes, rids, eids, whole=cfg.get("whole_box", False))
        out.append(f"\n## {title} (marked: relation in Wikidata R(e))\n")
        out.append(md(RELS, [[f"{t(near[i, j])} {'✓' if has(int(near[i, j]), r) else '✗'}" for j, r in enumerate(rids)] for i in range(len(near))]))
    lo, hi = boxes.corners()
    out.append("\n## Table 4 (right): closest boxes to an entity (marked: relation in Wikidata R(e))\n")
    cols, names = [], []
    for n in ENTS:
        e = eid_of(kb, n)
        if e is None:
            continue
        names.append(n)
        d = dist_all(boxes.points(vecs[e:e + 1].to(lo.device).float()), lo, hi, whole=cfg.get("whole_box", False))[0].topk(10, largest=False).indices.tolist()
        cols.append([f"{props['label'][r]} {'✓' if has(e, r) else '✗'}" for r in d])
    out.append(md(names, [[c[i] for c in cols] for i in range(10)]))
    return out


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    kb = train.load_kb(cfg)
    props = pl.read_parquet(Path(cfg.data) / "properties.parquet").with_row_index("rid")
    text = "\n".join(main_tables(cfg, kb, props))
    p = Path(cfg.run_dir) / cfg.stage.name / "qualitative.md"
    p.write_text(text + "\n")
    print(text, f"\nwrote {p}")


if __name__ == "__main__":
    main()

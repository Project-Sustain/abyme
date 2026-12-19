"""InKB micro-F1 on the six ED test sets (paper 5.1; plan ruling 11) for the trained stage in `stage`.
Variants: cand (given candidate lists), pershina (AIDA, Table 2), nocand (argmax over the whole KB, Table 3).
CLI (from fturner/): python -m abyme.polar_duck.eval arm=duck stage=s3 [variant=pershina|nocand]"""
import datetime
import json
import subprocess
from pathlib import Path

import hydra
import numpy as np
import polars as pl
import torch
from omegaconf import DictConfig

from abyme.polar_duck import train
from abyme.polar_duck.mine import encode_kb, load_trained, topk_dot

NAMES = ["aida", "msnbc", "aquaint", "ace2004", "cweb", "wiki"]


def score(df, pred_wid, col):
    """Per-mention rows (id, correct, pred_wid, gold) + candidate recall. InKB over ALL rows: a null gold, a gold outside the
    list and an empty list (pred None) are all wrong; nothing is dropped."""
    gold = df["gold"].to_list()
    correct = [p is not None and p == g for p, g in zip(pred_wid, gold)]
    recall = float(np.mean([g is not None and g in c for g, c in zip(gold, df[col])]))
    return pl.DataFrame(dict(id=df["id"], correct=correct, pred_wid=pl.Series(pred_wid, dtype=pl.Int64), gold=pl.Series(gold, dtype=pl.Int64))), recall


def kb_vecs(cfg, tok, model, kb, device):
    p = Path(cfg.run_dir) / cfg.stage.name / "entity_vecs.npy"
    if p.exists():
        return torch.from_numpy(np.load(p))
    vecs = encode_kb(model, tok, kb, cfg.n_e, cfg.enc_batch, device, cfg.workers)
    if cfg.save_vecs:
        np.save(p, vecs.numpy())
    return vecs


def run(cfg, tok, model, device, kb):
    v = cfg.variant
    col, names = ("pershina", ["aida"]) if v == "pershina" else ("candidates", NAMES)
    dfs = {n: pl.read_parquet(Path(cfg.data) / "eval" / f"{n}.parquet") for n in names}
    mv = {n: train.encode_mentions(model, tok, d, cfg.n_m_eval, cfg.enc_batch, device) for n, d in dfs.items()}
    wids = np.array(list(kb.wid2eid))  # eid -> wikipedia_id (dict keeps eid order)
    pred = {}
    if v == "nocand":
        keys = kb_vecs(cfg, tok, model, kb, device).to(device)
        pred = {n: wids[topk_dot(keys, mv[n], 1)[:, 0].numpy()].tolist() for n in names}
    else:
        cl = {n: [[kb.wid2eid[w] for w in c if w in kb.wid2eid] for c in d[col]] for n, d in dfs.items()}  # candidates outside the KB can't be scored
        uniq = sorted({e for c in cl.values() for x in c for e in x})
        idx = {e: i for i, e in enumerate(uniq)}
        ev = train.encode_entities(model, tok, kb, uniq, cfg.n_e, cfg.enc_batch, device)
        for n in names:
            p = train.predict(mv[n], ev, [[idx[e] for e in c] for c in cl[n]])
            pred[n] = [int(wids[uniq[i]]) if i >= 0 else None for i in p]
    res, f1, rec = {}, {}, {}
    for n in names:
        res[n], rec[n] = score(dfs[n], pred[n], col)
        f1[n] = 100 * float(res[n]["correct"].mean())
    out = Path(cfg.run_dir) / cfg.stage.name / "results"
    out.mkdir(parents=True, exist_ok=True)
    pl.concat([r.with_columns(dataset=pl.lit(n)).select("dataset", "id", "correct", "pred_wid", "gold") for n, r in res.items()]).write_parquet(out / f"{v}.parquet")
    commit = subprocess.run(["git", "-C", str(Path(cfg.root) / "abyme/seedrec"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    summ = dict(arm=cfg.arm.name, seed=cfg.seed, stage=cfg.stage.name, variant=v, f1=f1, avg=float(np.mean(list(f1.values()))) if len(f1) == len(NAMES) else None,
                cand_recall=rec, n={n: len(r) for n, r in res.items()})
    (out / f"{v}.json").write_text(json.dumps(summ, indent=2))
    Path(cfg.ledger).parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.ledger, "a") as f:
        f.write(json.dumps({**summ, "commit": commit, "date": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
    return summ


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    tok, model, _, device = load_trained(cfg)
    print(json.dumps(run(cfg, tok, model, device, train.load_kb(cfg)), indent=2))


if __name__ == "__main__":
    main()

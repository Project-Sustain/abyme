"""Full-KB entity encoding, hard-negative mining (paper App. D: closest representations of each entity) and the
brute-force dot-product top-k that eval.py's no-candidate variant reuses.
CLI (from fturner/): python -m abyme.polar_duck.mine arm=duck stage=s1 [save_vecs=true]"""
import time
from pathlib import Path

import hydra
import numpy as np
import polars as pl
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from abyme.polar_duck import train
from abyme.polar_duck.data import _pad, entity_ids


def load_trained(cfg):
    """(tok, model, boxes, device) in eval mode with the stage's own <run_dir>/<stage>/best.pt:
    build() loads stage.init, so we point init at the stage itself."""
    cfg.stage.init = cfg.stage.name
    tok, model, boxes = train.build(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    if boxes is not None:
        boxes.to(device).eval()  # StdPolarBoxes must use its running stats
    return tok, model, boxes, device


class _Chunks(Dataset):
    """Item j = eids [j*chunk, (j+1)*chunk) tokenised, length-sorted and padded into ONE (ids, mask) pair, so DataLoader workers do the CPU work;
    few tensors per item keeps the open fds under the node's `ulimit -n` ("received 0 items of ancdata")."""

    def __init__(self, tok, kb, n_e, chunk):
        self.tok, self.kb, self.n_e, self.chunk = tok, kb, n_e, chunk

    def __len__(self):
        return -(-len(self.kb.titles) // self.chunk)

    def __getitem__(self, j):
        lo, n = j * self.chunk, min(self.chunk, len(self.kb.titles) - j * self.chunk)
        seqs = [entity_ids(self.tok, t, x, self.n_e) for t, x in zip(self.kb.titles.slice(lo, n), self.kb.texts.slice(lo, n))]
        order = np.argsort([len(s) for s in seqs], kind="stable")
        return torch.from_numpy(lo + order), _pad(self.tok, [seqs[i] for i in order])


@torch.no_grad()
def encode_kb(model, tok, kb, n_e, batch_size, device, workers, chunk=50_000):
    """Entity-tower vectors of ALL entities -> float16 (N, d) on CPU, eid order. Streams chunks instead of tokenising the whole KB up front."""
    device = torch.device(device)
    was = model.training
    model.eval()
    ds, out, t0 = _Chunks(tok, kb, n_e, chunk), None, time.time()
    for j, (eids, (all_ids, all_mask)) in enumerate(DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=2 if workers else None)):
        for s in range(0, len(eids), batch_size):
            ids, mask = all_ids[s:s + batch_size], all_mask[s:s + batch_size]
            L = int(mask.sum(1).max())  # rows are length-sorted: trim each batch to its own longest row
            ids, mask = ids[:, :L], mask[:, :L]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v = model.encode_entities(ids.to(device), mask.to(device))
            if out is None:
                out = torch.empty(len(kb.titles), v.shape[1], dtype=torch.float16)
            out[eids[s:s + len(ids)]] = v.to("cpu", torch.float16)
        print(f"encode_kb chunk {j + 1}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
    model.train(was)
    return out


@torch.no_grad()
def topk_dot(keys, q, k, self_ids=None, qchunk=4096, kchunk=1_000_000):
    """(len(q), k) int64 indices of the keys with the largest dot product with each query (-1 where fewer than k keys exist),
    excluding key self_ids[i] for query i. `keys` stays resident on its device; the key axis is scanned in kchunk slices
    so the (qchunk, kchunk) score matrix stays small."""
    out = []
    for a in range(0, len(q), qchunk):
        qa, bs, bi = q[a:a + qchunk].to(keys.device, keys.dtype), None, None
        for lo in range(0, len(keys), kchunk):
            s = qa @ keys[lo:lo + kchunk].T
            if self_ids is not None:
                r = self_ids[a:a + qchunk].to(s.device) - lo
                ok = (r >= 0) & (r < s.shape[1])
                s[ok.nonzero().squeeze(1), r[ok]] = -torch.inf
            sc, ix = s.topk(min(k, s.shape[1]), dim=1)
            ix = ix + lo
            if bs is not None:
                sc, ix = torch.cat([bs, sc], 1), torch.cat([bi, ix], 1)
                sc, p = sc.topk(min(k, sc.shape[1]), dim=1)
                ix = ix.gather(1, p)
            bs, bi = sc, ix
        out.append(bi.masked_fill(bs == -torch.inf, -1).cpu())
    return torch.cat(out)


def query_eids(cfg, kb):
    """Unique gold eids of every later stage's training mentions (blink_train, AIDA train and dev)."""
    w = pl.concat([pl.read_parquet(Path(cfg.data) / f"{f}.parquet", columns=["gold"]) for f in ("blink_train", "eval/aida_train", "eval/aida_dev")])
    return np.unique([kb.wid2eid[x] for x in w["gold"].drop_nulls().unique() if x in kb.wid2eid])


def mine(cfg, kb, vecs, device, k=10, block=65536):
    """neighbours (N, k) int32: top-k other entities by dot product for each query entity, -1 rows elsewhere (what train.py reads)."""
    keys, nb, g, t0 = vecs.to(device), np.full((len(vecs), k), -1, np.int32), query_eids(cfg, kb), time.time()
    for a in range(0, len(g), block):
        q = torch.from_numpy(g[a:a + block])
        nb[g[a:a + block]] = topk_dot(keys, keys[q.to(device)], k, self_ids=q).numpy()
        print(f"mine {min(a + block, len(g))}/{len(g)} queries {time.time() - t0:.0f}s", flush=True)
    return nb


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    tok, model, _, device = load_trained(cfg)
    kb, out, t0 = train.load_kb(cfg), Path(cfg.run_dir) / cfg.stage.name, time.time()
    vecs = encode_kb(model, tok, kb, cfg.n_e, cfg.enc_batch, device, cfg.workers)
    print(f"encoded {len(vecs)} entities in {time.time() - t0:.0f}s", flush=True)
    if cfg.save_vecs:
        np.save(out / "entity_vecs.npy", vecs.numpy())
    t0 = time.time()
    np.save(out / "neighbours.npy", mine(cfg, kb, vecs, device))
    print(f"mined in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

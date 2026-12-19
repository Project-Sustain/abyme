"""Duck training, one Hydra entry for stages s1/s2/s3/aida (paper 3.2, App. D, App. G).
Also the helpers mine.py / eval.py reuse: load_kb, build, encode_entities, encode_mentions, predict."""
import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import polars as pl
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from abyme.polar_duck import norm_mention
from abyme.polar_duck.data import _pad, duck_mask, entity_ids, make_batch, mention_ids, sample_hard
from abyme.polar_duck.duck import CartesianBoxes, PolarBoxes, StdPolarBoxes, box_l2, duck_rows, ed_loss
from abyme.polar_duck.model import BiEncoder, add_special_tokens, encode_relations

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_kb(cfg):
    """KB tables: titles/texts (polars Series), wid2eid, relations as CSR (rel_ptr (N+1,) int64, rel_idx int32 rids), n_rels."""
    d = Path(cfg.data)
    ent = pl.read_parquet(d / "entities.parquet")
    N = len(ent)
    rid = pl.read_parquet(d / "properties.parquet", columns=["pid"]).with_row_index("rid")
    r = (ent.with_row_index("eid").select("eid", "qid").join(pl.read_parquet(d / "relations.parquet"), on="qid")
         .explode("pids").join(rid, left_on="pids", right_on="pid").sort("eid", "rid"))
    rel_ptr = np.concatenate([[0], np.cumsum(np.bincount(r["eid"].to_numpy(), minlength=N))]).astype(np.int64)
    return SimpleNamespace(titles=ent["title"], texts=ent["text"], wid2eid=dict(zip(ent["wikipedia_id"].to_list(), range(N))),
                           rel_ptr=rel_ptr, rel_idx=r["rid"].to_numpy().astype(np.int32), n_rels=np.diff(rel_ptr))


def load_rel_emb(cfg):
    """Frozen relation vectors (R, d); computed once from (label, description) and cached as data/rel_emb.pt."""
    p = Path(cfg.data) / "rel_emb.pt"
    if not p.exists():
        props = pl.read_parquet(Path(cfg.data) / "properties.parquet")
        pairs = [(a or "", b or "") for a, b in zip(props["label"], props["description"])]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")  # arms may start together; replace is atomic
        torch.save(encode_relations(pairs, cfg.model_name, max_len=cfg.n_r, device=dev), tmp)
        os.replace(tmp, p)
    return torch.load(p, weights_only=True)


def build(cfg):
    """(tokenizer, BiEncoder, boxes | None) on CPU; loads the stage's `init` checkpoint strictly."""
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = BiEncoder(cfg.model_name, cfg.grad_ckpt)
    add_special_tokens(tok, model)
    boxes = None
    if cfg.arm.boxes:
        cls = dict(polar=PolarBoxes, polar_std=StdPolarBoxes, cartesian=CartesianBoxes)[cfg.arm.boxes]
        rel = load_rel_emb(cfg)
        if cfg.get("rel_std", False):  # frozen vectors are ~99% one shared direction (rel_emb probe); fixed transform, so no running stats
            rel = (rel - rel.mean(0)) / rel.std(0).clamp_min(1e-8)
        boxes = cls(rel, model.mention.config.hidden_size, cfg.delta_min)
    if cfg.stage.init:
        ck = torch.load(Path(cfg.run_dir) / cfg.stage.init / "best.pt", map_location="cpu", weights_only=True)
        assert (ck["boxes"] is None) == (boxes is None), "checkpoint and arm disagree on boxes"
        model.load_state_dict(ck["model"])
        if boxes is not None:
            boxes.load_state_dict(ck["boxes"])
    return tok, model, boxes


@torch.no_grad()
def _encode(model, encode, tok, seqs, batch_size, device):
    device = torch.device(device)
    was = model.training
    model.eval()
    out = None
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))  # similar lengths share a batch -> little padding
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        ids, mask = _pad(tok, [seqs[i] for i in idx])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = encode(ids.to(device), mask.to(device))
        if out is None:
            out = torch.empty(len(seqs), v.shape[1], dtype=torch.float16)
        out[idx] = v.to("cpu", torch.float16)
    model.train(was)
    return out


def encode_entities(model, tok, kb, eids, n_e, batch_size, device):
    """Entity-tower vectors of the given eids -> float16 (len(eids), d) on CPU, in the order of `eids`."""
    seqs = [entity_ids(tok, kb.titles[e], kb.texts[e], n_e) for e in eids]
    return _encode(model, model.encode_entities, tok, seqs, batch_size, device)


def encode_mentions(model, tok, rows, n_m, batch_size, device):
    """Mention-tower vectors -> float16 (len(rows), d) on CPU. `rows`: polars DataFrame with left, mention, right."""
    seqs = [mention_ids(tok, a, m, b, n_m) for a, m, b in zip(rows["left"], rows["mention"], rows["right"])]
    return _encode(model, model.encode_mentions, tok, seqs, batch_size, device)


def predict(m_vecs, e_vecs, cand_lists):
    """Per mention: the candidate (an index into e_vecs, as given in its cand list) with the largest dot product; -1 if the list is empty."""
    return [c[int((e_vecs[c].float() @ m.float()).argmax())] if len(c) else -1 for m, c in zip(m_vecs, cand_lists)]


def _with_eid(df, kb):
    """Adds `eid` and keeps only mentions whose gold is in the KB."""
    eid = pl.Series("eid", [kb.wid2eid.get(w) for w in df["gold"]], dtype=pl.Int64)
    return df.with_columns(eid).filter(pl.col("eid").is_not_null())


class Batches(Dataset):
    """Item j = the fully built micro-batch j (negatives, entity pool, token ids), so DataLoader workers do all of it.
    The rng is seeded per batch index, so a run is reproducible whatever the worker count."""

    def __init__(self, tok, kb, df, batches, st, n_e, neighbours, prior, seed):
        self.tok, self.kb, self.batches, self.st, self.n_e, self.nb, self.prior, self.seed = tok, kb, batches, st, n_e, neighbours, prior, seed
        self.left, self.mention, self.right, self.gold = df["left"], df["mention"], df["right"], df["eid"].to_numpy()

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, j):
        st, rng = self.st, random.Random(self.seed * 1_000_003 + j)
        rows, golds, negs = [], [], []
        for i in self.batches[j]:
            g = int(self.gold[i])
            hard = sample_hard([int(x) for x in self.nb[g] if x >= 0], st.n_hard, rng) if st.n_hard else []
            pri = [e for e in self.prior.get(norm_mention(self.mention[i]), ())[:st.n_prior] if e != g]
            rows.append(dict(left=self.left[i], mention=self.mention[i], right=self.right[i]))
            golds.append(g)
            negs.append(hard + pri)
        return make_batch(self.tok, rows, golds, negs, self.kb.titles, self.kb.texts, st.cap, st.n_m, self.n_e, rng)


def train_data(cfg, tok, kb):
    """(Batches dataset, total optimizer steps, steps per epoch). Each epoch is a fresh permutation, truncated to whole optimizer steps."""
    st, d = cfg.stage, Path(cfg.data)
    df = _with_eid(pl.read_parquet(d / f"{st.train}.parquet"), kb)
    if cfg.get("filter_rels", False) and st.min_rels > 0:  # App. D read as a data filter instead of a loss mask
        n0, df = len(df), df.filter(pl.Series(kb.n_rels[df["eid"].to_numpy()] >= st.min_rels))
        print(f"filter_rels: {len(df)} of {n0} mentions have a gold with >= {st.min_rels} relations", flush=True)
    per = len(df) // st.batch // st.accum * st.accum  # micro-batches per epoch
    assert per > 0, "fewer mentions than one optimizer step"
    spe = per // st.accum
    total = st.steps or st.epochs * spe
    rng = np.random.default_rng(cfg.seed)
    stream = np.concatenate([rng.permutation(len(df))[:per * st.batch] for _ in range(math.ceil(total / spe))])
    batches = stream[:total * st.accum * st.batch].reshape(-1, st.batch).tolist()
    nb = np.load(Path(cfg.run_dir) / st.neighbours / "neighbours.npy", mmap_mode="r") if st.n_hard else None
    prior = {}
    if st.n_prior:  # only the keys the training mentions need, mapped to eids
        keys = list({norm_mention(m) for m in df["mention"]})
        p = pl.read_parquet(d / "priors.parquet").filter(pl.col("mention").is_in(keys))
        prior = {m: [kb.wid2eid[w] for w in c if w in kb.wid2eid] for m, c in zip(p["mention"], p["cands"])}
    return Batches(tok, kb, df, batches, st, cfg.n_e, nb, prior, cfg.seed), total, spe


def make_validator(cfg, tok, kb, device):
    """model -> accuracy. Blink stages: acc@1 of fixed dev mentions against their golds + random entities.
    AIDA (stage.val set): candidate-restricted accuracy on the dev file."""
    st, d = cfg.stage, Path(cfg.data)
    if st.val:
        df = _with_eid(pl.read_parquet(d / f"{st.val}.parquet"), kb)
        cands = [[kb.wid2eid[w] for w in c if w in kb.wid2eid] for c in df["candidates"]]
        uniq = sorted({e for c in cands for e in c})
        idx = {e: i for i, e in enumerate(uniq)}
        cl, gold = [[idx[e] for e in c] for c in cands], df["eid"].to_list()

        def val(model):
            p = predict(encode_mentions(model, tok, df, st.n_m, cfg.enc_batch, device),
                        encode_entities(model, tok, kb, uniq, cfg.n_e, cfg.enc_batch, device), cl)
            return float(np.mean([i >= 0 and uniq[i] == g for i, g in zip(p, gold)]))
        return val
    df = _with_eid(pl.read_parquet(d / "blink_dev.parquet"), kb)
    df = df.sample(min(cfg.n_val_mentions, len(df)), seed=0)
    gold, N = df["eid"].to_numpy(), len(kb.n_rels)
    pool = np.union1d(gold, np.random.default_rng(0).choice(N, min(cfg.n_val_random, N), replace=False))
    pos = torch.from_numpy(np.searchsorted(pool, gold))

    def val(model):
        e = encode_entities(model, tok, kb, pool.tolist(), cfg.n_e, cfg.enc_batch, device).float().to(device)
        m = encode_mentions(model, tok, df, st.n_m, cfg.enc_batch, device).float().to(device)
        pred = torch.cat([(m[i:i + 1024] @ e.T).argmax(1) for i in range(0, len(m), 1024)]).cpu()
        return (pred == pos).float().mean().item()
    return val


def step_loss(model, boxes, b, cfg, kb, gen, device):
    """Paper 3.2 'Overall optimization objective' for one micro-batch -> (loss, {loss, ed, duck, l2} floats)."""
    st = cfg.stage
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        m = model.encode_mentions(b["m_ids"].to(device), b["m_mask"].to(device))
        e = model.encode_entities(b["e_ids"].to(device), b["e_mask"].to(device))
    m, e, pos = m.float(), e.float(), b["pos"].to(device)  # the Duck term runs in fp32
    ed = ed_loss(m, e, pos)
    loss, duck, l2 = ed, ed.new_zeros(()), ed.new_zeros(())
    if boxes is not None:
        mask = duck_mask(b["gold"], kb.n_rels, st.min_rels)
        g = b["gold"][mask].tolist()
        counts = torch.from_numpy(kb.n_rels[g])
        if counts.sum() > 0:  # no mention passes the mask, or none has a relation
            lo, hi = boxes.corners()
            mask = mask.to(device)
            rows = boxes.points(torch.cat([e[pos][mask], m[mask]]))  # R(m) = R(e*): gold-entity rows, then mention rows
            row = torch.repeat_interleave(torch.arange(len(g)), counts)
            pos_row = torch.cat([row, row + len(g)]).to(device)
            rid = torch.from_numpy(np.concatenate([kb.rel_idx[kb.rel_ptr[x]:kb.rel_ptr[x + 1]] for x in g])).long()
            pos_rid = torch.cat([rid, rid]).to(device)
            row_loss, used = duck_rows(rows, pos_row, pos_rid, lo, hi, cfg.k, st.alpha, cfg.gamma, gen, cfg.get("whole_box", False))
            duck, l2 = row_loss.sum() / len(pos), box_l2(lo, hi, used)
            loss = ed + cfg.lambda_duck * (duck + cfg.lambda_l2 * l2)
    return loss, dict(loss=loss.item(), ed=ed.item(), duck=duck.item(), l2=l2.item())


def run(cfg):
    st = cfg.stage
    random.seed(cfg.seed), np.random.seed(cfg.seed), torch.manual_seed(cfg.seed)
    out = Path(cfg.run_dir) / st.name
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kb = load_kb(cfg)
    tok, model, boxes = build(cfg)
    model.to(device).train()
    if boxes is not None:
        boxes.to(device)
    ds, total, spe = train_data(cfg, tok, kb)
    loader = DataLoader(ds, batch_size=None, num_workers=cfg.workers, prefetch_factor=2 if cfg.workers else None)
    params = list(model.parameters()) + (list(boxes.parameters()) if boxes is not None else [])
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    warm = max(1, round(cfg.warmup_frac * total))  # App. G: linear warmup, then constant
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    gen = torch.Generator(device).manual_seed(cfg.seed)
    validate = make_validator(cfg, tok, kb, device)
    val_every = spe if st.val else max(1, total // cfg.n_val)
    log = open(out / "train_log.jsonl", "w")
    step, win, nm, t0, last, best = 0, {}, 0, time.time(), 0, -1.0
    for j, b in enumerate(loader):
        loss, parts = step_loss(model, boxes, b, cfg, kb, gen, device)
        (loss / st.accum).backward()
        win = {k: win.get(k, 0.0) + v for k, v in parts.items()}
        nm += 1
        if (j + 1) % st.accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        step += 1
        do_val = step % val_every == 0 or step == total
        if step % cfg.log_every and not do_val:
            continue
        rec = {"step": step, **{k: v / nm for k, v in win.items()}, "lr": sched.get_last_lr()[0], "s_step": (time.time() - t0) / (step - last)}
        if device.type == "cuda":
            rec["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        if do_val:
            rec["val"] = validate(model)
            if rec["val"] > best:
                best = rec["val"]
                torch.save({"model": model.state_dict(), "boxes": boxes.state_dict() if boxes is not None else None, "step": step,
                            "val": best, "cfg": OmegaConf.to_container(cfg, resolve=True)}, out / "best.pt")
        log.write(json.dumps(rec) + "\n"), log.flush()
        print(json.dumps(rec), flush=True)
        win, nm, t0, last = {}, 0, time.time(), step


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()

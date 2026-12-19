"""Tests for mine.py (and the toy-data builder test_eval / test_qualitative reuse). Run as a module; prints ok."""
import os
import random
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, even on a GPU host

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir
from transformers import AutoModel, AutoTokenizer, RobertaConfig

from abyme.polar_duck import train
from abyme.polar_duck.mine import _Chunks, encode_kb, load_trained, mine, query_eids, topk_dot

N, P = 50, 20
SETS = ["aida", "msnbc", "aquaint", "ace2004", "cweb", "wiki"]


def toy(tmp, n_rel_max=11):
    """Tiny random RoBERTa + toy KB/mention parquet under tmp; saves a random s1 best.pt for arm duck (boxes) and notypes (no boxes).
    Returns cfg_of(arm, *overrides)."""
    rnd, data = random.Random(0), Path(tmp) / "data" / "duck"
    (data / "eval").mkdir(parents=True)
    tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-large")
    AutoModel.from_config(RobertaConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                                        max_position_embeddings=130, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)).save_pretrained(Path(tmp) / "tiny")
    tok.save_pretrained(Path(tmp) / "tiny")
    A, B = "red green blue black white grey pink gold".split(), "cat dog fox owl bat ant bee elk yak emu".split()
    titles, wid = [f"{A[i % 8]} {B[i // 8]}" for i in range(N)], [100 + i for i in range(N)]
    pl.DataFrame(dict(wikipedia_id=wid, title=titles, qid=[f"Q{i}" if i < 45 else None for i in range(N)],
                      text=[f"{t} is a thing about {A[i % 8]}." for i, t in enumerate(titles)])).write_parquet(data / "entities.parquet")
    pl.DataFrame(dict(pid=[f"P{j}" for j in range(P)], label=[f"prop {j}" for j in range(P)], description=[f"does thing {j}" for j in range(P)])).write_parquet(data / "properties.parquet")
    pl.DataFrame(dict(qid=[f"Q{i}" for i in range(45)], pids=[[f"P{j}" for j in rnd.sample(range(P), i % n_rel_max)] for i in range(45)])).write_parquet(data / "relations.parquet")

    def mentions(n):
        g = [rnd.randrange(N) for _ in range(n)]
        cands = [[wid[x]] + [wid[y] for y in rnd.sample(range(N), 4)] for x in g]
        return pl.DataFrame(dict(id=[f"m{i}" for i in range(n)], dataset="x", left=[f"we saw the {A[x % 8]}" for x in g], mention=[titles[x] for x in g],
                                 right="in the wild .", gold=[wid[x] for x in g], candidates=cands, pershina=[c[:2] for c in cands]))
    mentions(60).write_parquet(data / "blink_train.parquet")
    for n, m in [("aida_train", 30), ("aida_dev", 20)] + [(s, 25) for s in SETS]:
        mentions(m).write_parquet(data / "eval" / f"{n}.parquet")
    common = [f"root={tmp}", f"model_name={Path(tmp) / 'tiny'}", "workers=0", "n_e=32", "n_r=64", "n_m_eval=32", "enc_batch=8", f"ledger={tmp}/ledger.jsonl"]

    def cfg_of(arm="duck", *ov):
        with initialize_config_dir(str(Path(train.__file__).parent / "conf"), version_base="1.3"):
            return compose("config", overrides=[f"arm={arm}", "stage=s1", *common, *ov])
    for arm in ("duck", "notypes"):
        cfg = cfg_of(arm)
        _, model, boxes = train.build(cfg)
        (Path(cfg.run_dir) / "s1").mkdir(parents=True)
        torch.save({"model": model.state_dict(), "boxes": boxes.state_dict() if boxes else None}, Path(cfg.run_dir) / "s1" / "best.pt")
    return cfg_of


if __name__ == "__main__":
    t0 = time.time()
    # topk_dot == naive full matmul + topk, never self, across query/key chunk boundaries
    g = torch.Generator().manual_seed(0)
    keys, qid = torch.randn(200, 16, generator=g), torch.randperm(200, generator=g)[:37]
    s = keys[qid] @ keys.T
    s[torch.arange(37), qid] = -torch.inf
    got = topk_dot(keys, keys[qid], 10, self_ids=qid, qchunk=8, kchunk=64)
    assert torch.equal(got, s.topk(10, dim=1).indices) and not (got == qid[:, None]).any()
    # without exclusion k=1 is the plain argmax (what eval's nocand uses)
    s2 = keys[qid] @ keys.T
    assert torch.equal(topk_dot(keys, keys[qid], 1, qchunk=8, kchunk=64), s2.argmax(1, keepdim=True))

    cfg_of = toy(tempfile.mkdtemp())
    cfg = cfg_of("duck")
    kb = train.load_kb(cfg)
    tok, model, boxes, device = load_trained(cfg)
    saved = torch.load(Path(cfg.run_dir) / "s1" / "best.pt", weights_only=True)
    assert torch.equal(model.entity.embeddings.word_embeddings.weight, saved["model"]["entity.embeddings.word_embeddings.weight"]) and boxes is not None
    assert not boxes.training and not model.training  # StdPolarBoxes needs running stats

    # encode_kb == train.encode_entities on the whole toy KB, same order (several chunks, 2 workers)
    vecs = encode_kb(model, tok, kb, cfg.n_e, 8, "cpu", 2, chunk=16)
    ref = train.encode_entities(model, tok, kb, list(range(N)), cfg.n_e, 8, "cpu")
    assert vecs.dtype == torch.float16 and vecs.shape == ref.shape == (N, 64)
    eids, pair = _Chunks(tok, kb, cfg.n_e, 16)[0]
    assert len(pair) == 2 and pair[0].shape[0] == len(eids) == 16  # 2 tensors per item, not 2 per batch (fd limit)
    assert torch.allclose(vecs.float(), ref.float(), atol=5e-3), (vecs.float() - ref.float()).abs().max()

    # mine(): queried rows = naive top-10 without self, every other row -1
    q = query_eids(cfg, kb)
    assert 0 < len(q) < N
    v32 = torch.randn(N, 64, generator=g)  # a random toy model gives near-identical vectors (ties); mining itself is model-free
    nb = mine(cfg, kb, v32, "cpu", block=7)
    s = v32[q] @ v32.T
    s[torch.arange(len(q)), torch.from_numpy(q)] = -torch.inf
    assert nb.dtype == np.int32 and nb.shape == (N, 10)
    assert np.array_equal(nb[q], s.topk(10, dim=1).indices.numpy()) and not (nb[q] == q[:, None]).any()
    rest = np.setdiff1d(np.arange(N), q)
    assert (nb[rest] == -1).all()
    print(f"ok ({time.time() - t0:.0f}s)")

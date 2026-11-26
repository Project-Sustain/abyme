import datetime
import json
import subprocess
import numpy as np
import pandas as pd
import hydra

from pathlib import Path
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig

from harness.hops import load_graph, nearest_gold_hops

METRICS = {}
def metric(name):
    def register(fn):
        METRICS[name] = fn
        return fn
    return register

def _in_top(t, k):
    return t["rank"].le(k).groupby(t["id"]).sum()

@metric("hits")
def hits(t, k):
    return _in_top(t, k).gt(0).astype(float)

@metric("recall")
def recall(t, k):
    return _in_top(t, k) / t.groupby("id").size()

@metric("f1")
def f1(t, k):
    return 2 * _in_top(t, k) / (k + t.groupby("id").size())

@metric("setf1")
def setf1(t, k=None):
    # the list's own F1: 2c / (len(list) + n); equals f1@k for a list of exactly k nodes
    found = t["rank"].notna().groupby(t["id"]).sum()
    return 2 * found / (t.groupby("id")["list_len"].first() + t.groupby("id").size())

@metric("mrr")
def mrr(t, k=None):
    rank = t["rank"] if k is None else t["rank"].where(t["rank"] <= k)
    return (1 / rank.groupby(t["id"]).min()).fillna(0.0)

def score(t, names):
    '''
        t: one row per gold with columns id and rank
        Returns one row per question, one column per metric
    '''
    out = {}
    for name in names:
        base, _, k = name.lower().partition("@")
        if base not in METRICS:
            raise ValueError(f"ERROR: Unknown metric {name!r}; Known metrics: {sorted(METRICS)}")
        out[name] = METRICS[base](t, int(k) if k else None)
    
    return pd.DataFrame(out)

def score_slices(t, cfg):
    out = {"all": score(t, cfg.metrics)}
    found = t["rank"].notna()
    for name, query in cfg.slices.items():
        in_slice = t.eval(query, engine="python")
        other = (found & ~in_slice).astype(int)
        above = other.groupby(t["id"]).cumsum() - other   # t is sorted by id, then rank
        out[name] = score(t[in_slice].assign(rank=(t["rank"] - above)[in_slice]), cfg.slice_metrics)
    return pd.concat(out, axis=1)

def score_hops(entities, qa, ranks, names, hub_degree, graph=None, cap=4):
    '''
        Undirected KG hops from each seed to the question's nearest gold (0 if the seed is a gold)
        seedhops@k: mean over the first k seeds, where cap stands for "cap or more, or unreachable"
        seedfar@k: share of the first k seeds at cap
        wronghops@k: mean over the non-gold seeds among the first k (seedhops@k = (1 - precision@k) * wronghops@k);
            NaN when there are none, so the mean runs over questions with at least one wrong seed
        seedhops_nohub@k, seedfar_nohub@k, wronghops_nohub@k: the same without paths through nodes of degree > hub_degree
        An empty list scores as all far. Returns one row per question, one column per metric
    '''
    parsed = [(name, *name.partition("@")[::2]) for name in names]
    row = pd.Series(range(len(entities)), index=entities["entity"])
    nodes = ranks.set_index("id")["nodes"].loc[qa["id"]].str[:max(int(k) for _, _, k in parsed)]
    golds = qa["golds"].map(lambda gs: [g["entity"] for g in gs])
    flat = lambda lists: (row.loc[[e for l in lists for e in l]].to_numpy(np.int64), np.r_[0, np.cumsum([len(l) for l in lists])])
    indptr, indices = graph or load_graph(entities["entity"])
    seed_rows, seed_ptr = flat(nodes)
    hops = {}
    for suffix, hub in (("", 0), ("_nohub", hub_degree)):
        flat_hops = nearest_gold_hops(indptr, indices, *flat(golds), seed_rows, seed_ptr, cap, hub)
        hops[suffix] = [flat_hops[a:b] for a, b in zip(seed_ptr, seed_ptr[1:])]
    fns = {"seedhops": lambda h: h.mean() if len(h) else float(cap), "seedfar": lambda h: (h == cap).mean() if len(h) else 1.0,
           "wronghops": lambda h: h[h > 0].mean() if (h > 0).any() else np.nan}   # only a gold is 0 hops from a gold
    out = {}
    for name, base, k in parsed:
        fn, nohub, _ = base.partition("_nohub")
        out[name] = [fns[fn](h[:int(k)]) for h in hops[nohub]]
    return pd.DataFrame(out, index=pd.Index(qa["id"], name="id"))

def select_rows(qa, rankings, variant, subset):
    if "variant" in qa:
        qa = qa[qa["variant"] == variant]
    if subset:
        qa = qa[qa["subset"]]
        rankings = rankings[rankings["id"].isin(qa["id"])]   # lets a full-split ranking be read on the subset
    return qa, rankings

def read_entities(entities_path):
    return pd.read_csv(entities_path, sep="\t")

def read_rankings(rankings_path):
    return pd.read_json(rankings_path, lines=True, dtype={"id": str})

def read_qa(qa_path):
    return pd.read_json(qa_path, lines=True, dtype={"id": str})

def validate_rankings(entities, qa, ranks, expected_k=50):
    '''
        Check the rankings file and fail loudly. 
        It must have exactly one line per question in the QA file, and each list must hold the expected number of distinct IDs from entities.tsv. 
        A ranker that silently skips hard questions would otherwise score higher.
        
        ranks: A dataframe of each question ID and its associated rankings
        expected_k: The top-K budget of entities associated with each question
    '''

    dupes = ranks.loc[ranks["id"].duplicated(), "id"]
    assert dupes.empty, f"ERROR: Only one row per question. Rows ranked twice or more: {dupes.head().tolist()}"

    missing = set(qa["id"]) - set(ranks["id"])
    extra = set(ranks["id"]) - set(qa["id"])
    assert not missing and not extra, f"ERROR: {len(missing)} questions unranked; {len(extra)} unknown ids"

    size = ranks["nodes"].map(len)
    assert size.le(expected_k).all(), f"ERROR: Exceeds top-k budget"
    assert ranks["nodes"].map(lambda n: len(set(n))).eq(size).all(), "ERROR: Lists repeat nodes"
    assert ranks["nodes"].explode().dropna().isin(entities["entity"]).all(), "ERROR: A retrieved node is not in the pool of valid nodes"

def create_golds_table(entities, qa, ranks):
    golds = qa[["id", "golds"]].explode("golds", ignore_index=True)
    golds = pd.concat([golds[["id"]], pd.json_normalize(golds["golds"])], axis=1)
    entities["popular"] = entities.index < 100
    gold_table = golds.merge(entities, on="entity", how="left", validate="many_to_one")

    r = ranks[["id", "nodes"]].explode("nodes", ignore_index=True).rename(columns={"nodes": "entity"})
    r = r.dropna(subset=["entity"])   # an empty list explodes to NaN; it must not take rank 1
    r["rank"] = r.groupby("id").cumcount()+1
    gold_table = gold_table.merge(r, on=["id", "entity"], how="left", validate="many_to_one")
    list_len = pd.DataFrame({"id": ranks["id"], "list_len": ranks["nodes"].map(len)})
    gold_table = gold_table.merge(list_len, on="id", how="left", validate="many_to_one")
    gold_table = gold_table.sort_values(["id", "rank"], na_position="last")

    return gold_table
    
def flatten(metrics_dict):
    line = {k: v for k, v in metrics_dict.items() if k not in ("slices", "select")}
    line["select"] = metrics_dict["select"]["value"]
    line |= {f"{s}/{k}": v for s, d in metrics_dict["slices"].items() for k, v in d.items()}

    return line

def get_metrics_dict(cfg, gold_table, scores):
    def num(v):
        return None if pd.isna(v) else float(v)

    summary = scores.mean()
    slices = {}
    for s in scores.columns.get_level_values(0).unique():
        golds = len(gold_table) if s == "all" else len(gold_table.query(cfg.slices[s], engine="python"))
        slices[s] = {"questions": int(scores[s].notna().any(axis=1).sum()), 
                     "golds": golds, 
                     **{m: num(v) for m, v in summary[s].items()}}

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    date = datetime.datetime.now().isoformat(timespec="seconds")
    return {"arm": cfg.name, "seed": cfg.seed, "split": cfg.split, "variant": cfg.variant,
            "subset": bool(cfg.subset), "list_length": float(gold_table.groupby("id")["list_len"].first().mean()),
            "commit": commit, "date": date,
            "select": {"metric": cfg.select, "value": slices["all"][cfg.select]},
            "slices": slices}

def record_evaluation(cfg, gold_table, scores):
    metrics_dict = get_metrics_dict(cfg, gold_table, scores)

    results = Path(HydraConfig.get().runtime.output_dir, "results")
    results.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.split}.{cfg.variant}" + (".subset" if cfg.subset else "")

    (results / f"{stem}.json").write_text(json.dumps(metrics_dict, indent=2))
    gold_table.to_parquet(results / f"{stem}.golds.parquet", index=False)

    per_question = scores.copy()
    per_question.columns = [f"{s}/{m}" for s, m in per_question.columns]   # ("all", "recall@20") -> "all/recall@20"
    per_question.rename_axis("id").reset_index().to_parquet(results / f"{stem}.questions.parquet", index=False)

    with open(cfg.ledger_path, "a") as f:
        f.write(json.dumps(flatten(metrics_dict)) + "\n")


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    entities = read_entities(cfg.entities_path)
    qa = read_qa(cfg.qa_path)

    assert ("variant" in qa) == (cfg.variant != "orig"), f"ERROR: variant {cfg.variant!r} does not match {cfg.qa_path}"
    rankings = read_rankings(cfg.rankings_path)
    qa, rankings = select_rows(qa, rankings, cfg.variant, cfg.subset)
    validate_rankings(entities, qa, rankings, cfg.budget)
    
    gold_table = create_golds_table(entities, qa, rankings)
    scores = score_slices(gold_table, cfg)
    scores = pd.concat([scores, pd.concat({"all": score_hops(entities, qa, rankings, cfg.hop_metrics, cfg.hub_degree)}, axis=1)], axis=1)

    record_evaluation(cfg, gold_table, scores)

if __name__ == "__main__":
    main()
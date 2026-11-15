import datetime
import json
import subprocess
import pandas as pd
import hydra

from pathlib import Path
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig


ENTITIES = ["entities.tsv"]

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
    for name, query in cfg.slices.items():
        s = t.query(query, engine="python")
        out[name] = score(s.assign(rank=s["filtered_rank"]), cfg.slice_metrics)
    return pd.concat(out, axis=1)

def add_filtered_rank(t):
    t = t.sort_values(["id", "rank"], na_position="last")
    found = t["rank"].notna().astype(int)
    above = found.groupby(t["id"]).cumsum() - found
    return t.assign(filtered_rank=t["rank"] - above)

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
    assert ranks["nodes"].explode().isin(entities["entity"]).all(), "ERROR: A retrieved node is not in the pool of valid nodes"

def create_golds_table(entities, qa, ranks):
    golds = qa[["id", "golds"]].explode("golds", ignore_index=True)
    golds = pd.concat([golds[["id"]], pd.json_normalize(golds["golds"])], axis=1)
    entities["popular"] = entities.index < 100
    gold_table = golds.merge(entities, on="entity", how="left", validate="many_to_one")

    r = ranks[["id", "nodes"]].explode("nodes", ignore_index=True).rename(columns={"nodes": "entity"})
    r["rank"] = r.groupby("id").cumcount()+1
    gold_table = gold_table.merge(r, on=["id", "entity"], how="left", validate="many_to_one")

    return add_filtered_rank(gold_table)
    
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
            "commit": commit, "date": date,
            "select": {"metric": cfg.select, "value": slices["all"][cfg.select]},
            "slices": slices}

def record_evaluation(cfg, gold_table, scores):
    metrics_dict = get_metrics_dict(cfg, gold_table, scores)

    results = Path(HydraConfig.get().runtime.output_dir, "results")
    results.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.split}.{cfg.variant}"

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
    if "variant" in qa:
        qa = qa[qa["variant"] == cfg.variant]

    rankings = read_rankings(cfg.rankings_path)
    validate_rankings(entities, qa, rankings, cfg.budget)
    
    gold_table = create_golds_table(entities, qa, rankings)
    scores = score_slices(gold_table, cfg)

    record_evaluation(cfg, gold_table, scores)

if __name__ == "__main__":
    main()
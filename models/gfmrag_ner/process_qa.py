import datetime
import json
import sys
import time
import urllib.request
import hydra
import numpy as np
import pandas as pd

from multiprocessing.dummy import Pool as ThreadPool
from pathlib import Path
from omegaconf import DictConfig

PROMPT_SOURCE = "models/gfmrag_ner/llm_ner_model.py, copied from gfm-rag b3e4321"

def read_questions(cfg):
    qa = pd.read_json(cfg.qa_path, lines=True, dtype={"id": str})
    assert ("variant" in qa) == (cfg.variant != "orig"), f"ERROR: variant {cfg.variant!r} does not match {cfg.qa_path}"
    if "variant" in qa:
        qa = qa[qa["variant"] == cfg.variant]
    if cfg.get("subset", False):
        qa = qa[qa["subset"]]
    return qa[["id", "question"]]

def read_lines(path):
    return [json.loads(l) for l in open(path)] if Path(path).exists() else []

def ner_one(ner, row):
    '''One NER call; returns the line to write, or None on error so that the next run retries it.'''
    from gfmrag.graph_index_construction.utils import extract_json_dict
    try:
        t = time.time()
        out = ner.extract(row["question"])
        seconds = time.time() - t
        surface = list(out["entities"])
        try:
            names = extract_json_dict(out["raw"])["named_entities"]
            if len(names) == len(surface):
                surface = [str(n) for n in names]
        except Exception:
            pass    # unparseable reply: keep the cleaned mentions
        return {"id": row["id"], "mentions": out["entities"], "surface": surface,
                "raw": out["raw"], "thinking": out["thinking"], "seconds": seconds}
    except Exception as e:
        print(f"NER failed for id {row['id']}: {e!r}", file=sys.stderr)
        return None

def run_ner(questions, ner, out_path, threads):
    done = {r["id"] for r in read_lines(out_path)}
    todo = [r for r in questions.to_dict("records") if r["id"] not in done]
    written = 0
    with ThreadPool(threads) as pool, open(out_path, "a") as f:
        for line in pool.imap_unordered(lambda r: ner_one(ner, r), todo):
            if line:
                f.write(json.dumps(line) + "\n")
                f.flush()
                written += 1
    return {"todo": len(todo), "written": written, "failed": len(todo) - written}

def _get_json(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return json.load(r)
    except Exception as e:
        print(f"WARNING: could not read {url}: {e!r}", file=sys.stderr)
        return None

def write_ner_meta(cfg, out_path):
    rows = read_lines(out_path)
    base = cfg.ner.base_url
    tags = _get_json(f"{base}/api/tags")
    version = _get_json(f"{base}/api/version")
    digest = next((m["digest"] for m in (tags or {}).get("models", []) if m["name"] == cfg.ner.model), None)
    meta = {"model": cfg.ner.model, "think": cfg.ner.think, "temperature": cfg.ner.temperature,
            "num_predict": cfg.ner.num_predict, "base_url": base, "prompt": PROMPT_SOURCE,
            "date": datetime.date.today().isoformat(), "rows": len(rows),
            "seconds": sum(r["seconds"] for r in rows),   # summed over calls; wall time is lower with threads
            "no_mentions": sum(not r["mentions"] for r in rows),
            "parse_failures": sum('"named_entities"' not in (r["raw"] or "") for r in rows),
            "ollama_digest": digest, "ollama_version": (version or {}).get("version")}
    Path(f"{out_path}.meta.json").write_text(json.dumps(meta, indent=2))

def check_ner_meta(cfg, ner_path):
    meta_path = Path(f"{ner_path}.meta.json")
    if not meta_path.exists() or not Path(ner_path).exists():   # no cached rows to protect
        return
    meta = json.loads(meta_path.read_text())
    want = {"model": cfg.ner.model, "think": cfg.ner.think, "temperature": cfg.ner.temperature,
            "num_predict": cfg.ner.num_predict, "prompt": PROMPT_SOURCE}   # base_url is left out: the tunnel port may change
    diffs = [f"{k}: cached {meta.get(k)!r}, config {v!r}" for k, v in want.items() if meta.get(k) != v]
    if diffs:
        sys.exit(f"ERROR: {ner_path} was made with different NER settings:\n  " + "\n  ".join(diffs) +
                 f"\nDelete {ner_path} and {meta_path} to rerun with the new settings, or set the cached values back.")

def clean(mentions, surface):
    out_m, out_s, seen = [], [], set()
    for m, s in zip(mentions, surface):
        if m and m not in seen:
            seen.add(m)
            out_m.append(m)
            out_s.append(s)
    return out_m, out_s

def link(ner_rows, linker, kind, k):
    cleaned = []
    for r in ner_rows:
        m, s = clean(r["mentions"], r["surface"])
        cleaned.append((r["id"], m, m if kind == "colbert" else s))
    strings = sorted({q for _, _, qs in cleaned for q in qs})
    found = linker(strings, k) if strings else {}
    return [{"id": i, "mentions": m, "links": [[[e, s] for e, s in found[q]] for q in qs]} for i, m, qs in cleaned]

def colbert_linker(model_name, entity_ids, names):
    from gfmrag.graph_index_construction.entity_linking_model import ColbertELModel
    el = ColbertELModel(model_name_or_path=model_name, root="cache")
    el.index(names)
    el.entity_list = list(entity_ids)   # shortcut: relies on ColbertELModel.entity_list, re-check if gfm-rag is updated

    def linker(strings, k):
        out = {}
        for i in range(0, len(strings), 1024):
            chunk = strings[i:i + 1024]
            for s, hits in el(chunk, topk=k).items():
                out[s] = [(h["entity"], float(h["score"])) for h in hits]
        return out
    return linker

def dense_linker(model, E, entity_ids):
    import torch

    def linker(strings, k):
        out = {}
        for i in range(0, len(strings), 256):
            chunk = strings[i:i + 256]
            q = model.encode_query(chunk, normalize_embeddings=True, convert_to_tensor=True)
            scores, idx = torch.topk(q.to(E.device, E.dtype) @ E.T, min(k, E.shape[0]), dim=1)
            for s, sc, ix in zip(chunk, scores.float().tolist(), idx.tolist()):
                out[s] = [(entity_ids[j], v) for j, v in zip(ix, sc)]
        return out
    return linker

def merge(links, how, budget):
    '''links: per mention, [[entity_id, score], ...] best first. Returns (nodes, index of the mention that supplied each).'''
    rounds = 1 if how == "top1" else max(map(len, links), default=0)
    nodes, intents, taken = [], [], set()
    for r in range(rounds):
        for m, cands in enumerate(links):
            if r < len(cands) and cands[r][0] not in taken and len(nodes) < budget:
                taken.add(cands[r][0])
                nodes.append(cands[r][0])
                intents.append(m)
    return nodes, intents

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

@hydra.main(version_base="1.3", config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    assert isinstance(cfg.ner.think, bool), f"ERROR: ner.think must be true or false, got {cfg.ner.think!r}"
    questions = read_questions(cfg)
    ids = questions["id"].tolist()
    ner_tag = f"{cfg.ner.model.replace(':', '-')}.{'think' if cfg.ner.think else 'nothink'}"
    ner_path = Path(f"cache/ner/{cfg.split}.{cfg.variant}.{ner_tag}.jsonl")
    links_path = Path(f"cache/links/{cfg.split}.{cfg.variant}.{ner_tag}.{cfg.linker.kind}.jsonl")
    ner_path.parent.mkdir(parents=True, exist_ok=True)
    links_path.parent.mkdir(parents=True, exist_ok=True)

    entity_ids = pd.read_csv("cache/entity_ids.csv", index_col=0)["entity"].tolist()

    check_ner_meta(cfg, ner_path)   # guards both reuse and resume
    if not set(ids) <= {r["id"] for r in read_lines(ner_path)}:
        from .llm_ner_model import LLMNERModel
        ner = LLMNERModel(llm_api="ollama", model_name=cfg.ner.model, think=cfg.ner.think,
                          temperature=cfg.ner.temperature, num_predict=cfg.ner.num_predict, base_url=cfg.ner.base_url)
        write_ner_meta(cfg, ner_path)   # so an interrupted first run still leaves a meta file to check against
        print(run_ner(questions, ner, ner_path, cfg.ner.threads))
        write_ner_meta(cfg, ner_path)
    by_id = {r["id"]: r for r in read_lines(ner_path)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        sys.exit(f"ERROR: {len(missing)} questions have no NER line (first: {missing[0]}); rerun to retry them")
    ner_rows = [by_id[i] for i in ids]

    # an NER file newer than the links (rerun or resumed) makes the links stale
    if not set(ids) <= {r["id"] for r in read_lines(links_path)} or links_path.stat().st_mtime < ner_path.stat().st_mtime:
        if cfg.linker.kind == "colbert":
            from data.build_qa import id_name
            linker = colbert_linker(cfg.linker.model, entity_ids, [id_name(e) for e in entity_ids])
        else:
            import torch
            from harness.encode import load_encoder
            E = torch.from_numpy(np.load("cache/entity_embeddings.npy"))   # always encode.py's model: must match the cache
            assert E.shape[0] == len(entity_ids), f"ERROR: {E.shape[0]} cached vectors for {len(entity_ids)} entities"
            E = E.half().cuda() if torch.cuda.is_available() else E.float()
            linker = dense_linker(load_encoder(), E, entity_ids)
        write_jsonl(links_path, link(ner_rows, linker, cfg.linker.kind, cfg.budget))
    links_by_id = {r["id"]: r for r in read_lines(links_path)}

    rankings = []
    for i in ids:
        nodes, intents = merge(links_by_id[i]["links"], cfg.merge, cfg.budget)
        rankings.append({"id": i, "nodes": nodes, "intents": intents})
    write_jsonl(cfg.rankings_path, rankings)

    lengths = [len(r["nodes"]) for r in rankings]
    print(f"questions {len(ids)}, no mentions {sum(not links_by_id[i]['mentions'] for i in ids)}, mean list length {np.mean(lengths):.1f}")

if __name__ == "__main__":
    main()

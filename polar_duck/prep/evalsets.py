"""GENRE KILT-format ED files (+ Pershina candidates for AIDA test) -> data/duck/eval/<name>.parquet."""
import json
import pickle
import time
from pathlib import Path
from urllib.parse import unquote

import polars as pl

DATA = Path("/s/chopin/f/proj/fineET/fturner/data/duck")
FILES = dict(aida="aida-test", msnbc="msnbc-test", aquaint="aquaint-test", ace2004="ace2004-test", cweb="clueweb-test",
             wiki="wiki-test", aida_train="aida-train", aida_dev="aida-dev")
PKL = "lang_title2wikidataID-normalized_with_redirect.pkl"
PERSHINA_DOCS = range(1163, 1394)  # AIDA testb; GENRE's aida-test is exactly its 4485 in-KB mentions in document order


def resolve(title, t2id):
    """Exact KILT title, then only `_`->space and first-letter uppercase."""
    s = title.replace("_", " ")
    for t in (title, s, s[:1].upper() + s[1:]):
        if t in t2id:
            return t2id[t]


def pershina_mentions(pdir, docs):
    """In-KB ENTITY lines of the given docs in file order -> (text, [(url title, page id)])."""
    out = []
    for n in docs:
        ent = None
        for line in next(Path(pdir).glob(f"*/{n}")).read_text(encoding="utf-8").splitlines():
            f = dict(x.split(":", 1) for x in line.split("\t")[1:] if ":" in x)
            if line.startswith("ENTITY\t"):
                ent = (f["text"], []) if f["url"] != "NIL" else None  # GENRE keeps only in-KB mentions
                out += [ent] if ent else []
            elif line.startswith("CANDIDATE\t") and ent:
                ent[1].append((unquote(f["url"].rsplit("/wiki/", 1)[-1]), int(f["id"])))
    return out


def redirects(pkl, titles, q2w):
    """GENRE title->QIDs map (has 2019 redirects); keep only the missed titles, then free the 3.9 GB dict."""
    with open(pkl, "rb") as f:
        d = pickle.load(f)  # Meta's official GENRE release; keys are (lang, title)
    out = {}
    for t in titles:
        s = t.replace("_", " ")
        for k in (t, s, s[:1].upper() + s[1:]):
            ws = [q2w[q] for q in d.get(("en", k), ()) if q in q2w]
            if ws:
                out[t] = min(ws)  # lowest wikipedia_id for determinism
                break
    del d
    return out


def build(data=DATA, raw=None, pdir=None, docs=PERSHINA_DOCS, pkl=None):
    t0 = time.time()
    ents = pl.read_parquet(data / "entities.parquet", columns=["wikipedia_id", "title", "qid"])
    t2id = dict(zip(ents["title"], ents["wikipedia_id"]))
    kb = set(ents["wikipedia_id"])
    e = ents.drop_nulls("qid")
    recs = {n: [json.loads(l) for l in open((raw or data / "raw" / "genre") / f"{fn}-kilt.jsonl", encoding="utf-8")] for n, fn in FILES.items()}
    pm = pershina_mentions(pdir or data / "raw" / "PPRforNED" / "AIDA_candidates", docs)
    titles = {r["output"][0]["provenance"][0]["title"] for rs in recs.values() for r in rs} | {t for rs in recs.values() for r in rs for t in r["candidates"]} | {t for _, c in pm for t, _ in c}
    miss = [t for t in titles if t and resolve(t, t2id) is None]
    extra = redirects(pkl or data / "raw" / "genre" / PKL, miss, dict(zip(e["qid"], e["wikipedia_id"])))
    print(f"{len(titles)} distinct titles, {len(miss)} missed the KILT title map, {len(extra)} recovered via redirects")
    t2id.update(extra)  # exact keys, so resolve() hits them on its first try
    (data / "eval").mkdir(exist_ok=True)
    for name, rs in recs.items():
        gt = [r["output"][0]["provenance"][0]["title"] for r in rs]
        gold = [resolve(t, t2id) for t in gt]
        cands = [[w for w in (resolve(t, t2id) for t in r["candidates"]) if w is not None] for r in rs]
        df = pl.DataFrame(dict(
            id=[str(r["id"]) for r in rs], dataset=name, left=[r["meta"]["left_context"] for r in rs],
            mention=[r["meta"]["mention"] for r in rs], right=[r["meta"]["right_context"] for r in rs],
            gold=gold, candidates=cands),
            schema=dict(id=pl.Utf8, dataset=pl.Utf8, left=pl.Utf8, mention=pl.Utf8, right=pl.Utf8, gold=pl.Int64, candidates=pl.List(pl.Int64)))
        rec = lambda cs: sum(g in c for g, c in zip(gold, cs) if g is not None) / len(rs)
        print(f"{name}: {len(df)} mentions, gold resolved {df['gold'].is_not_null().mean():.2%}, "
              f"gold in candidates {rec(cands):.2%}, mean candidates {df['candidates'].list.len().mean():.1f}; "
              f"redirect fallback recovered {sum(t in extra for t in gt)} golds, {sum(t in extra for r in rs for t in r['candidates'])} candidates")
        if name == "aida":
            assert len(pm) == len(rs), f"Pershina has {len(pm)} in-KB mentions, GENRE aida has {len(rs)}"
            bad = sum(t.lower() != r["meta"]["mention"].lower() for (t, _), r in zip(pm, rs))  # surface forms differ in case/hyphen/expansion, order is what joins
            rid = lambda t, i: w if (w := resolve(t, t2id)) is not None else i if i in kb else None  # page id is the fallback key
            pc = [[w for w in (rid(t, i) for t, i in c) if w is not None] for _, c in pm]
            df = df.with_columns(pershina=pl.Series(pc, dtype=pl.List(pl.Int64)))
            print(f"  pershina: {len(pm)} joined, {bad} text mismatches (case-insensitive), gold in candidates {rec(pc):.2%}, "
                  f"mean candidates {sum(map(len, pc)) / len(pc):.1f}, {sum(t in extra for _, c in pm for t, _ in c)} candidates recovered by redirects")
        df.write_parquet(data / "eval" / f"{name}.parquet")
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    build()

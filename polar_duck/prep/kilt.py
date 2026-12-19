"""KILT knowledge source (jsonl) -> entities.parquet. Run: python -m abyme.polar_duck.prep.kilt"""
import json
from pathlib import Path

import polars as pl

DATA = Path("/s/chopin/f/proj/fineET/fturner/data/duck")
N_CHARS = 2000  # enough for the 128-token entity input (paper 4.1: title + initial sentences)


def body(paragraphs):
    out, n = [], 0
    for p in paragraphs[1:]:  # text[0] is the title
        if p.startswith("Section::::"):  # KILT section-header markup
            continue
        p = p.removeprefix("BULLET::::- ").removeprefix("BULLET::::").strip()
        if p:
            out.append(p)
            n += len(p) + 1
            if n >= N_CHARS:
                break
    return " ".join(out)[:N_CHARS]


def run(src, out):
    wid, title, qid, text = [], [], [], []
    with open(src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            wid.append(int(r["wikipedia_id"]))
            title.append(r["wikipedia_title"])
            qid.append((r.get("wikidata_info") or {}).get("wikidata_id"))
            text.append(body(r["text"]))
    df = pl.DataFrame({"wikipedia_id": wid, "title": title, "qid": qid, "text": text},
                      schema={"wikipedia_id": pl.Int64, "title": pl.String, "qid": pl.String, "text": pl.String})
    df = df.sort("wikipedia_id")  # row index = eid, stable across runs
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return df


if __name__ == "__main__":
    df = run(DATA / "raw/kilt/kilt_knowledgesource.json", DATA / "entities.parquet")
    n = df.height
    L = df["text"].str.len_chars()
    assert not df["text"].str.contains("Section::::").any()
    print("rows", n, "(expect 5903530)")
    print("qid coverage", df["qid"].is_not_null().sum() / n)
    print("empty texts", (L == 0).sum())
    print("text length quantiles", {q: L.quantile(q) for q in (0.01, 0.1, 0.5, 0.9, 0.99)})
    print(df.sample(3, seed=0))

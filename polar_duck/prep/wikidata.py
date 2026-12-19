"""Wikidata dump on stdin -> relations.parquet + properties.parquet.
Run: cat $RAW/wikidata/wikidata-20261130-all.json.gz.part{0..3} | pigz -dc | python -m abyme.polar_duck.prep.wikidata"""
import json
import re
import sys
import time
from pathlib import Path

import polars as pl

DATA = Path("/s/chopin/f/proj/fineET/fturner/data/duck")
ID = re.compile(rb'"id":"([QP]\d+)"')


def run(lines, entities, out_dir, log=sys.stderr):
    wanted = set(pl.read_parquet(entities, columns=["qid"])["qid"].drop_nulls().to_list())
    wanted_b = {q.encode() for q in wanted}
    rel, props, t0 = {}, {}, time.time()
    for i, line in enumerate(lines, 1):
        if i % 10_000_000 == 0:
            print(f"{i} lines, {len(rel)} matched, {time.time() - t0:.0f}s", file=log, flush=True)
        m = ID.search(line, 0, 200)  # id sits in the first bytes; skip the huge rest without parsing
        if not m:
            continue
        eid = m.group(1)
        if eid[:1] == b"Q" and eid not in wanted_b:
            continue
        e = json.loads(line.rstrip(b",\r\n"))
        if eid[:1] == b"Q":
            rel[e["id"]] = sorted(set(e.get("claims", {})))  # R(e): every property on the item, any rank (paper 3.1)
        else:
            props[e["id"]] = (e.get("labels", {}).get("en", {}).get("value"),
                              e.get("descriptions", {}).get("en", {}).get("value"))
    rdf = pl.DataFrame({"qid": list(rel), "pids": list(rel.values())},
                       schema={"qid": pl.String, "pids": pl.List(pl.String)})
    used = {p for ps in rel.values() for p in ps}
    pids = sorted((p for p in props if p in used), key=lambda p: int(p[1:]))  # row index = rid
    pdf = pl.DataFrame({"pid": pids, "label": [props[p][0] for p in pids], "description": [props[p][1] for p in pids]},
                       schema={"pid": pl.String, "label": pl.String, "description": pl.String})
    out_dir.mkdir(parents=True, exist_ok=True)
    rdf.write_parquet(out_dir / "relations.parquet")
    pdf.write_parquet(out_dir / "properties.parquet")
    return rdf, pdf, len(wanted), used - set(props)


if __name__ == "__main__":
    rdf, pdf, n_wanted, missing = run(sys.stdin.buffer, DATA / "entities.parquet", DATA)
    n_kilt = pl.scan_parquet(DATA / "entities.parquet").select(pl.len()).collect().item()
    sizes = rdf["pids"].list.len()
    print(f"matched QIDs {rdf.height} / wanted {n_wanted}")
    print("|R(e)| p10/p50/p90/max", [sizes.quantile(q) for q in (0.1, 0.5, 0.9)], sizes.max())
    print("share of KILT entities with >=5 relations", (sizes >= 5).sum() / n_kilt)  # unmatched count as 0; App. D threshold
    print("properties", pdf.height, "without English label", pdf["label"].is_null().sum(), "used but absent from dump", len(missing))
    q42 = rdf.filter(pl.col("qid") == "Q42")["pids"]
    print("Q42", q42[0].to_list()[:20] if q42.len() else None)
    top = rdf.explode("pids")["pids"].value_counts(sort=True).head(20).join(pdf, left_on="pids", right_on="pid", how="left").sort("count", descending=True)
    print(top.select("pids", "count", "label"))

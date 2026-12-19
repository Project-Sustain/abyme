"""Build the table behind the embedding-space plots: every entity and every query in one parquet file.

    cd seedrec && ../../envs/seedrec/bin/python -m data.build_table        # after harness/encode.py and the UMAP step

Reads cache/{entity,query}_ids.csv, cache/{entity,query}_umap2d.npy, text_entities.tsv and qa/*.jsonl.
Writes cache/table.parquet: entities first, then queries, each in vec_row order. The vectors stay in
cache/{kind}_embeddings.npy; `vec_row` points at a row in them.
  kind            'entity' or 'query'
  vec_row         row in cache/{kind}_embeddings.npy (and in any other per-kind array aligned with it)
  id              entity IRI, or query id (not unique across splits)
  split           train / test / validation for queries; null for entities
  name            entity: id_name(IRI), the Name text the encoder gets; query: the question
  label, comment, alt_names   every value of text_entities.tsv as list<string>; null for queries
  qwen3_x, qwen3_y            2-D UMAP of the Qwen3-Embedding-0.6B vectors
Ends with a read-back check of the written file.
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from data.build_qa import id_name

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "cache"
QA = ROOT.parent / "data" / "version_4.5" / "qa"
TEXT = ROOT.parent / "data" / "version_4.5" / "data" / "text_entities.tsv"
OUT = CACHE / "table.parquet"
SPLITS = {"train": 200_000, "test": 40_000, "validation": 40_000}  # the order encode.py concatenates them in


def ids(kind, column):
    """The ids file of a kind; its first column is the vec_row. Read as strings: query ids look like ints."""
    df = pd.read_csv(CACHE / f"{kind}_ids.csv", dtype=str)
    assert (df.iloc[:, 0].astype(int) == np.arange(len(df))).all(), f"{kind}_ids.csv is not in row order"
    return df[column]


def umap(kind, n):
    xy = np.load(CACHE / f"{kind}_umap2d.npy")
    assert xy.shape == (n, 2), f"{kind}_umap2d.npy {xy.shape} does not match {n} ids"
    return xy.astype(np.float32)


def entities():
    iris = ids("entity", "entity")
    text = pd.read_csv(TEXT, sep="\t", converters={c: json.loads for c in ("label", "comment", "alternativeName")})
    text = text.set_index("entity")
    assert iris.isin(text.index).all(), "an entity of entity_ids.csv is missing from text_entities.tsv"
    text = text.loc[iris]  # the lists as they are: a second label or comment is kept
    xy = umap("entity", len(iris))
    return pd.DataFrame({
        "kind": "entity", "vec_row": np.arange(len(iris), dtype=np.int64), "id": iris.to_numpy(), "split": None,
        "name": iris.map(id_name).to_numpy(), "label": text["label"].to_numpy(), "comment": text["comment"].to_numpy(),
        "alt_names": text["alternativeName"].to_numpy(), "qwen3_x": xy[:, 0], "qwen3_y": xy[:, 1],
    })


def queries():
    rows = []
    for split, size in SPLITS.items():
        with open(QA / f"{split}.jsonl", encoding="utf-8") as f:
            block = [json.loads(line) for line in f]
        assert len(block) == size and {r["split"] for r in block} == {split}, f"{split}.jsonl is not the expected block"
        rows += [(r["id"], split, r["question"]) for r in block]
    df = pd.DataFrame(rows, columns=["id", "split", "name"])
    want = ids("query", "id")
    assert len(df) == len(want) and (df["id"] == want).all(), "qa ids differ from query_ids.csv"
    xy = umap("query", len(df))
    df.insert(0, "vec_row", np.arange(len(df), dtype=np.int64))
    df.insert(0, "kind", "query")
    for c in ("label", "comment", "alt_names"):
        df[c] = None
    df["qwen3_x"], df["qwen3_y"] = xy[:, 0], xy[:, 1]
    return df


def check(n_entities, n_queries):
    """Read the file back: counts, key uniqueness, vec_row ranges, coordinates."""
    duckdb.sql(f"create view t as select * from '{OUT}'")
    q = lambda sql: duckdb.sql(sql).fetchall()
    assert q("select count(*) from t") == [(n_entities + n_queries,)]
    assert dict(q("select kind, count(*) from t group by kind")) == {"entity": n_entities, "query": n_queries}
    assert dict(q("select split, count(*) from t where kind = 'query' group by split")) == SPLITS
    assert q("select count(*) from t where kind = 'entity' and split is not null") == [(0,)]
    assert q("select count(*) from (select distinct kind, split, id from t)") == [(n_entities + n_queries,)]
    for kind, n in (("entity", n_entities), ("query", n_queries)):
        assert q(f"select min(vec_row), max(vec_row), count(distinct vec_row) from t where kind = '{kind}'") == [(0, n - 1, n)]
    assert q("select count(*) from t where qwen3_x is null or qwen3_y is null") == [(0,)]
    print(dict(q("select kind, count(*) from t group by kind")), dict(q("select split, count(*) from t where split is not null group by split")),
          f"{OUT.stat().st_size / 2**20:.0f} MiB")


def main():
    ent, qry = entities(), queries()
    pd.concat([ent, qry], ignore_index=True).to_parquet(OUT, index=False)
    check(len(ent), len(qry))


if __name__ == "__main__":
    main()

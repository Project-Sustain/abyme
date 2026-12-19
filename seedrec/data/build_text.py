"""Build text_entities.tsv: one row per pool entity with its English label, comment and alternate names.

    cd seedrec && ../../envs/seedrec/bin/python -m data.build_text

Reads version_4.5/data/yago-facts.ttl and yago-beyond-wikipedia.ttl, and the entity column of
version_4.5/qa/entities.tsv (the pool). Writes version_4.5/data/text_entities.tsv: entity, label, comment,
alternativeName, each text column a JSON list of English strings. Every pool entity gets a row (empty lists
when it has no English text), so encode.py covers the whole pool.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent / "data"
KG = ROOT / "version_4.5" / "data"
POOL = ROOT / "version_4.5" / "qa" / "entities.tsv"
OUT = KG / "text_entities.tsv"
COLS = ["rdfs:label", "rdfs:comment", "schema:alternateName"]


def main(kg, pool_path, out):
    with open(pool_path, encoding="utf-8", newline="") as f:
        pool = {row["entity"] for row in csv.DictReader(f, delimiter="\t")}

    text = defaultdict(lambda: defaultdict(set))
    for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
        with open(kg / ttl, encoding="utf-8") as f:
            for line in f:
                s, _, rest = line.partition("\t")
                p, _, o = rest.partition("\t")
                if p in COLS and '"@en' in o:  # also keeps @en-gb and @en-us
                    text[s][p].add(json.loads(o[: o.rindex('"') + 1]))

    outside = set(text) - pool
    assert not outside, f"{len(outside)} subjects outside the pool, e.g. {sorted(outside)[:3]}"

    no_text = len(pool - set(text))  # a key in text always holds at least one string
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["entity", "label", "comment", "alternativeName"])
        for e in sorted(pool):
            w.writerow([e] + [json.dumps(sorted(text[e][p]), ensure_ascii=False) for p in COLS])

    with open(out, encoding="utf-8") as f:
        written = sum(1 for _ in f) - 1  # minus the header
    assert written == len(pool), f"wrote {written} rows for {len(pool)} pool entities"
    print(f"{written:,} rows written; {no_text:,} with no English text")


if __name__ == "__main__":
    main(KG, POOL, OUT)

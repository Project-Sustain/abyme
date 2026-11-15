"""Build the entity table: one line per benchmark entity with what the entity-level slices need.

    python build_entities.py        # after build_qa.py

Reads qa/*.jsonl and the filtered YAGO 4.5 (data/). Writes qa/entities.tsv:
  entity       'yago:X'; every subject of the filtered KG
  train_golds  number of training-subset questions that have it as a gold (answer included); 0 = unseen
  homonyms     number of other entities with the same ID name once the parenthetical is dropped
The lines are sorted by train_golds, so the file read from the top is the popularity ranking (baseline
B0) and its first 100 entities are the popular ones that the metrics also report without.
It ends with the share of unseen / popular / homonym golds per role in validation and test.
"""
import json
from collections import Counter

from build_qa import KG, OUT, bare, id_name


def rows(split):
    with open(OUT / f"{split}.jsonl", encoding="utf-8") as f:
        yield from map(json.loads, f)


def pool():
    """Every subject of the filtered KG: the benchmark entities."""
    entities = set()
    for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
        with open(KG / ttl, encoding="utf-8") as f:
            entities.update(line.split("\t", 1)[0] for line in f if line.startswith("yago:"))
    return entities


def base_name(entity):
    """What homonyms share: 'yago:Gavin_Ward__u0028_footballer_u0029_' -> 'gavin ward'."""
    name = id_name(entity)
    return (bare(name) or name).lower()  # a name that is all parenthetical stays as it is


def self_test():
    assert base_name("yago:Gavin_Ward__u0028_footballer_u0029_") == base_name("yago:Gavin_Ward") == "gavin ward"
    assert base_name("yago:Silver_Anvil_Awards_Q92429087") == "silver anvil awards"
    assert base_name("yago:_u0028_Untitled_u0029_") == "(untitled)"


def main():
    self_test()
    golds = Counter()
    for row in rows("train"):
        if row["subset"]:
            golds.update(g["entity"] for g in row["golds"])
    entities = pool()
    assert set(golds) <= entities, "a gold is missing from the filtered KG"
    same_name = Counter(map(base_name, entities))
    ranked = sorted(entities, key=lambda e: (-golds[e], e))
    part = OUT / "entities.tsv.part"  # renamed only when complete
    with open(part, "w", encoding="utf-8") as dst:
        dst.write("entity\ttrain_golds\thomonyms\n")
        for e in ranked:
            dst.write(f"{e}\t{golds[e]}\t{same_name[base_name(e)] - 1}\n")
    part.rename(OUT / "entities.tsv")
    print(f"{len(entities):,} entities; a gold in the training subset: {len(golds) / len(entities):.1%}; "
          f"with a homonym: {sum(same_name[base_name(e)] > 1 for e in entities) / len(entities):.1%}")

    popular = set(ranked[:100])
    for split in ("validation", "test"):
        n, hit = Counter(), Counter()
        for row in rows(split):
            for g in row["golds"]:
                e, role = g["entity"], g["role"]
                n[role] += 1
                hit[role, "unseen"] += golds[e] == 0
                hit[role, "popular"] += e in popular
                hit[role, "homonym"] += same_name[base_name(e)] > 1
        for role in ("named", "hinted", "unmentioned", "answer"):
            print(split, role, {k: f"{hit[role, k] / n[role]:.1%}" for k in ("unseen", "popular", "homonym")},
                  f"of {n[role]:,} golds")


if __name__ == "__main__":
    main()

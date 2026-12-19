"""Build the compact QA table: one JSON line per question with its gold entities and their roles.

    python build_qa.py

Reads the benchmark CSVs and the entity names in the filtered YAGO 4.5 (data/). Writes
qa/{train,validation,test}.jsonl here and prints the role shares per split.

Role of a gold entity (lexical rules; plan check E0.6 audits them):
  answer       the answer entity
  named        one of its names (label, alias, or the name in its ID) occurs in the question
  hinted       not named, but a capitalised question word outside every named span shares its
               first five letters with a word of one of its names ("Nigerian" for Nigeria)
  unmentioned  neither; lower-case type words ("the same university as") do not count as hints

Each gold also gets `hops`: the number of supporting facts on the shortest path from it to the answer.
Two facts with the same literal value count as linked. It is null where the benchmark's facts do not
connect the gold to the answer. Each question gets `subset`: true for the fixed samples used while
exploring (about 50k train, 2k validation, 5k test questions).
"""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from data.filter_yago45 import QA, pname  # QA = folder of the benchmark CSVs

HERE = Path(__file__).parent
KG = HERE / "data"
OUT = HERE / "qa"
ESCAPE = re.compile(r"_[uU]([0-9A-F]{4})_")
SUBSET = {"train": 0.25, "validation": 0.05, "test": 0.125}  # share of each split: about 50k / 2k / 5k questions


def short(uri):
    """Benchmark URI -> 'yago:X' / 'schema:p' as in the TTL; literals pass through unchanged."""
    name = pname(uri)
    return name.decode() if name else uri


def id_name(entity):
    """'yago:Gavin_Ward__u0028_footballer_u0029_' -> 'Gavin Ward (footballer)'."""
    name = ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), entity.split(":", 1)[1])
    name = re.sub(r"(_Q\d+)?(_generic_instance)?$", "", name)
    return " ".join(name.replace("_", " ").split())


def load_names():
    """entity -> its English labels and aliases, from the filtered KG."""
    names = defaultdict(set)
    for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
        with open(KG / ttl, encoding="utf-8") as f:
            for line in f:
                parts = line.split("\t")
                if len(parts) > 3 and parts[1] in ("rdfs:label", "schema:alternateName"):
                    # shortcut: only \" is unescaped, other Turtle escapes stay literal; fix if names look wrong
                    names[parts[0]].add(parts[2][1 : parts[2].rindex('"')].replace('\\"', '"'))
    return names


def bare(name):
    """'Gavin Ward (footballer)' -> 'Gavin Ward'."""
    return re.sub(r"\s*\(.*\)$", "", name)


def all_names(entity, kg_names):
    """KG names plus the name in the ID, with and without its parenthetical."""
    name = id_name(entity)
    names = kg_names.get(entity, set()) | {name, bare(name)}
    return {n for n in names if n and n != "Generic instance"}  # YAGO's label for every generic instance


def find(names, question):
    """Span of the longest name in the question at word boundaries, else None. If no name occurs
    as written, a second pass lets the punctuation between its words differ ("A.R. Gurney")."""
    for loose in (False, True):
        for name in sorted(names, key=len, reverse=True):
            words = re.findall(r"[^\W_]+", name)
            pattern = r"[\W_]+".join(map(re.escape, words)) if loose and words else re.escape(name)
            flags = re.IGNORECASE if len(name) > 3 else 0  # "US", "WHO": short aliases only in their own case
            m = re.search(rf"(?<!\w){pattern}(?!\w)", question, flags)
            if m:
                return list(m.span())
    return None


def stems(words):
    return {w[:5].lower() for w in words if len(w) > 3}


def roles(question, answer, names):
    """names: entity -> set of names, for every gold of one question. Returns entity -> (role, span)."""
    spans = {e: find(n, question) for e, n in names.items() if e != answer}
    rest = list(question)
    for start, end in filter(None, spans.values()):
        rest[start:end] = " " * (end - start)
    # [1:] because the first word of a sentence is capitalised whatever it is
    hints = stems(w for w in re.findall(r"\w+", "".join(rest))[1:] if w[0].isupper())
    out = {}
    for e, n in names.items():
        if e == answer:
            out[e] = ("answer", None)
        elif spans[e]:
            out[e] = ("named", spans[e])
        elif hints & stems(re.findall(r"\w+", " ".join(n))):
            out[e] = ("hinted", None)
        else:
            out[e] = ("unmentioned", None)
    return out


def hops(facts, answer):
    """Entity or literal -> number of facts on the shortest path to the answer; absent if not connected."""
    near = defaultdict(set)
    for s, _, o in facts:
        near[s].add(o)
        near[o].add(s)
    dist, queue = {answer: 0}, [answer]
    for term in queue:  # the list grows while it is read, which makes this breadth-first
        for other in near[term]:
            if other not in dist:
                dist[other] = dist[term] + 1
                queue.append(other)
    return dist


def self_test():
    assert id_name("yago:Gavin_Ward__u0028_footballer_u0029_") == "Gavin Ward (footballer)"
    assert id_name("yago:Dutch_language_generic_instance") == "Dutch language"
    assert id_name("yago:Men_U0027_S_Doubles_Q27607002") == "Men'S Doubles"
    assert all_names("yago:Gavin_Ward__u0028_footballer_u0029_", {}) == {"Gavin Ward (footballer)", "Gavin Ward"}
    assert short("http://schema.org/memberOf") == "schema:memberOf" and short("1996") == "1996"
    q = "Which Nigerian player at USC is a member of the same club as Ömer Ateş?"
    names = {
        "yago:A": {"Ömer Ateş"},
        "yago:N": {"Nigeria"},
        "yago:C": {"Kayseri Erciyesspor"},
        "yago:U": {"University of Southern California", "USC"},
        "yago:X": {"us"},
        "yago:Ans": {"Saturday Erimuya"},
    }
    got = roles(q, "yago:Ans", names)
    assert got["yago:A"] == ("named", [q.index("Ömer"), len(q) - 1])
    assert got["yago:U"][0] == "named" and q[slice(*got["yago:U"][1])] == "USC"
    assert got["yago:N"] == ("hinted", None)  # "Nigerian"
    assert got["yago:C"] == ("unmentioned", None)  # "club" is a type word, not a hint
    assert got["yago:X"] == ("unmentioned", None)  # short alias must not match in another case
    assert got["yago:Ans"] == ("answer", None)
    # a name that belongs to another gold is not a hint: Ingmar's span is blanked before hints are read
    got = roles("Which university did Ingmar Bergman's sibling attend?", "yago:Uni",
                {"yago:I": {"Ingmar Bergman"}, "yago:E": {"Erik Bergman"}, "yago:Uni": {"Uppsala University"}})
    assert got["yago:E"] == ("unmentioned", None)
    # the punctuation between a name's words may differ from the question's
    assert find({"A. R. Gurney"}, "Did A.R. Gurney write it?") == [4, 15]
    got = hops([["yago:A", "p", "yago:B"], ["yago:B", "p", "yago:Ans"], ["yago:C", "p", "6"],
                ["yago:Ans", "p", "6"], ["yago:D", "p", "yago:E"]], "yago:Ans")
    assert (got["yago:B"], got["yago:A"], got["yago:C"]) == (1, 2, 2)  # C through the shared literal "6"
    assert "yago:D" not in got  # the benchmark sometimes leaves out the fact that links two others


def main():
    self_test()
    csv.field_size_limit(sys.maxsize)
    kg_names = load_names()
    OUT.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        shares, depths, picked = Counter(), Counter(), 0
        part = OUT / f"{split}.jsonl.part"  # renamed only when complete
        with open(QA / f"YAGO_{split}.csv", newline="") as src, open(part, "w", encoding="utf-8") as dst:
            for row in csv.DictReader(src):
                facts = [[short(x) for x in t] for t in json.loads(row["supporting_facts_uri"])]
                answer = short(row["answer_uri"])
                predicates = defaultdict(set)
                for s, p, o in facts:
                    for e in (s, o):
                        if e.startswith("yago:"):
                            predicates[e].add(p)
                assert answer in predicates, f"{split} {row['id']}: answer not in its supporting facts"
                tagged = roles(row["question"], answer, {e: all_names(e, kg_names) for e in predicates})
                depth = hops(facts, answer)
                golds = [
                    {"entity": e, "role": tagged[e][0], "span": tagged[e][1], "hops": depth.get(e),
                     "predicates": sorted(predicates[e])}
                    for e in predicates
                ]
                shares.update(g["role"] for g in golds)
                depths.update(str(g["hops"]) for g in golds if g["role"] != "answer")
                # seeded by the question's own id, so the choice is the same on every run and in any row order
                subset = random.Random(f"{split}/{row['id']}").random() < SUBSET[split]
                picked += subset
                record = {"split": split, "id": row["id"], "subset": subset, "question": row["question"],
                          "answer": answer, "facts": facts, "golds": golds}
                dst.write(json.dumps(record, ensure_ascii=False) + "\n")
        part.rename(OUT / f"{split}.jsonl")
        n = sum(shares.values()) - shares["answer"]
        print(split, {r: f"{shares[r] / n:.1%}" for r in ("named", "hinted", "unmentioned")},
              f"of {n:,} non-answer golds", flush=True)
        print(f"  subset: {picked:,} questions; hops of non-answer golds:",
              {h: f"{c / n:.1%}" for h, c in sorted(depths.items())}, flush=True)


if __name__ == "__main__":
    main()

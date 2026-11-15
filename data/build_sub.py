"""Build the name-substitution variants of the questions (`sub`): a named gold's name gives way to its class.

    python build_sub.py        # after build_qa.py

  sub_one  one named gold of the question is replaced (picked by a seed)
  sub_all  every named gold is replaced

Reads qa/{validation,test}.jsonl and the filtered YAGO 4.5 (data/). Writes qa/{validation,test}.sub.jsonl:
rows like the QA rows plus `variant`, with roles and spans tagged again on the new question, and
`substituted` on every gold. Questions without a replaceable named gold get no rows.

The class is one of the entity's rdf:types, written as in its ID ("a football club"): the most common
among the benchmark entities, taking classes with a Wikipedia article first. It is never the entity's
description: that text is the node's own text view, so it would hand the answer to a text retriever.
A name written in lower case ("male actor") is not replaced, nor is an entity whose only class
carries its own name (the English language).
"""
import json
import random
import re
from collections import Counter, defaultdict

from build_entities import rows
from build_qa import KG, OUT, all_names, bare, find, id_name, load_names, roles


def load_types():
    """entity -> its classes (rdf:type), from the filtered KG."""
    types = defaultdict(set)
    for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
        with open(KG / ttl, encoding="utf-8") as f:
            for line in f:
                parts = line.split("\t")
                if len(parts) > 3 and parts[1] == "rdf:type":
                    types[parts[0]].add(parts[2])
    return types


def phrase(cls):
    """'yago:Football_club__u0028_association_football_u0029_' -> 'a football club'."""
    label = bare(id_name(cls))
    if cls.startswith("schema:"):  # schema.org names are CamelCase: 'TVSeries' -> 'TV Series'
        label = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", label)
    label = label.lower()
    # shortcut: the article goes by spelling, so "an hour" or "a unincorporated area" come out wrong; fix if it matters
    return ("an " if re.match(r"[aeio]|u(?!ni|\.s)", label) else "a ") + label


def pick_class(entity, names, types, size):
    """The entity's most common class whose phrase does not contain one of the entity's own names.
    Classes with a Wikipedia article (no _Q suffix) go first: "university", not "open-access publisher"."""
    for cls in sorted(types.get(entity, ()), key=lambda c: (bool(re.search(r"_Q\d+$", c)), -size[c], c)):
        if not find(names, phrase(cls)):  # "English language" is the only class of the English language
            return cls
    return None


def substitute(question, names, text):
    """Put text in place of every occurrence of a name, of the quotes around it and of an article before it.
    None if no name occurs."""
    changed = False
    while span := find(names, question):  # ends: pick_class made sure that text holds none of the names
        a, b = span
        if question[a - 1 : a] in ("'", '"') and question[b : b + 1] == question[a - 1]:  # 'Ted' -> a movie
            a, b = a - 1, b + 1
        a = re.search(r"(\b(the|an?) )?$", question[:a], re.IGNORECASE).start()
        new = text
        if re.search(r"\b(which|what) $", question[:a], re.IGNORECASE):  # "Which NHL player": no article here
            new = text.partition(" ")[2]
        elif a == 0:
            new = text[0].upper() + text[1:]
        question = question[:a] + new + question[b:]
        changed = True
    return question if changed else None


def self_test():
    assert phrase("yago:Football_club__u0028_association_football_u0029_") == "a football club"
    assert phrase("schema:TVSeries") == "a tv series" and phrase("schema:CreativeWork") == "a creative work"
    assert phrase("yago:University") == "a university" and phrase("yago:Award_Q618779") == "an award"
    beatles = {"The Beatles", "Beatles"}
    got = substitute("Which city hosts the Beatles and a Beatles museum?", beatles, "a band")
    assert got == "Which city hosts a band and a band museum?"  # both occurrences, no "a a band"
    assert substitute("The Beatles formed where?", beatles, "a band") == "A band formed where?"
    assert substitute("Which city bathes in light?", beatles, "a band") is None
    assert substitute("Which Beatles album has 'Yesterday'?", beatles, "a band") == "Which band album has 'Yesterday'?"
    assert substitute("Who sang 'Yesterday'?", {"Yesterday"}, "a song") == "Who sang a song?"
    types = {"yago:U": {"yago:University", "yago:Open-Access_Publisher_Q45400320"}, "yago:E": {"yago:English_language"}}
    size = Counter({"yago:University": 5, "yago:Open-Access_Publisher_Q45400320": 1})
    assert pick_class("yago:U", {"Tel Aviv University"}, types, size) == "yago:University"
    assert pick_class("yago:E", {"English language", "English"}, types, size) is None


def main():
    self_test()
    kg_names, types = load_names(), load_types()
    size = Counter(c for classes in types.values() for c in classes)
    for split in ("validation", "test"):
        n = Counter()
        part = OUT / f"{split}.sub.jsonl.part"  # renamed only when complete
        with open(part, "w", encoding="utf-8") as dst:
            for row in rows(split):
                names = {g["entity"]: all_names(g["entity"], kg_names) for g in row["golds"]}
                # a name written all in lower case is an adjective or a common noun ("male actor"): it stays
                spans = {g["entity"]: g["span"] for g in row["golds"]
                         if g["role"] == "named" and not row["question"][slice(*g["span"])].islower()}
                # longest span first: a name inside another ("Michigan" in "University of Michigan") goes with it
                named = sorted(spans, key=lambda e: spans[e][0] - spans[e][1])
                text = {e: phrase(c) for e in named if (c := pick_class(e, names[e], types, size))}
                n["questions"] += 1
                n["named golds"] += len(named)
                n["named golds without a usable class"] += len(named) - len(text)
                if not text:
                    continue
                n["questions with a replaceable gold"] += 1
                one = random.Random(f"{split}/{row['id']}").choice(sorted(text))  # same pick on every run
                for variant, chosen in (("sub_one", [one]), ("sub_all", list(text))):
                    question, done = row["question"], set()
                    for e in chosen:
                        new = substitute(question, names[e], text[e])
                        if new:  # None when a longer name that contained this one is already gone
                            question = new
                            done.add(e)
                    tagged = roles(question, row["answer"], names)
                    golds = [dict(g, role=tagged[g["entity"]][0], span=tagged[g["entity"]][1],
                                  substituted=g["entity"] in done) for g in row["golds"]]
                    dst.write(json.dumps(dict(row, variant=variant, question=question, golds=golds),
                                         ensure_ascii=False) + "\n")
                    n[variant, "replaced"] += len(done)
                    n.update((variant, g["role"]) for g in golds if g["substituted"])
        part.rename(OUT / f"{split}.sub.jsonl")
        print(split, {k: f"{v:,}" for k, v in n.items() if isinstance(k, str)}, flush=True)
        for variant in ("sub_one", "sub_all"):
            print(f"  {variant}: {n[variant, 'replaced']:,} golds replaced; their role in the new question:",
                  {r: n[variant, r] for r in ("named", "hinted", "unmentioned")}, flush=True)


if __name__ == "__main__":
    main()

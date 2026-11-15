import csv
import json
from collections import defaultdict

DATA = "/s/chopin/f/proj/fineET/fturner/data/Dataset/YAGO/version_4.5/data"
COLS = ["rdfs:label", "rdfs:comment", "schema:alternateName"]

text = defaultdict(lambda: defaultdict(set))
for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
    with open(DATA+ "/" + ttl, encoding="utf-8") as f:
        for line in f:
            s, _, rest = line.partition("\t")
            p, _, o = rest.partition("\t")
            if p in COLS and '"@en' in o:  # also keeps @en-gb and @en-us
                text[s][p].add(json.loads(o[: o.rindex('"') + 1]))

with open("data/text_entities.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["entity", "label", "comment", "alternativeName"])
    for e in sorted(text):
        w.writerow([e] + [json.dumps(sorted(text[e][p]), ensure_ascii=False) for p in COLS])
    
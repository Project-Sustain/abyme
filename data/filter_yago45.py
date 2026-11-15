"""Cut YAGO 4.5 down to the Dynamic-KGQA entities, streaming from the zip (nothing is inflated).

    python filter_yago45.py            # full run
    python filter_yago45.py 5000000    # smoke test: first 5M lines per file, output left as *.part

From yago-facts.ttl and yago-beyond-wikipedia.ttl it keeps every line whose subject is a
benchmark entity, except literals tagged with a non-English language and Wikipedia page links
other than the English one. Taxonomy and schema are copied whole. It ends with the coverage numbers for plan check E0.1.
"""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
ZIP = HERE / "archive" / "yago-4.5.0.2.zip"
QA = HERE.parent / "version_4.6" / "qa"
OUT = HERE / "data"

FILTERED = ["yago-facts.ttl", "yago-beyond-wikipedia.ttl"]
WHOLE = ["yago-taxonomy.ttl", "yago-schema.ttl"]
PREFIX = {"http://yago-knowledge.org/resource/": "yago:", "http://schema.org/": "schema:"}


def pname(uri):
    """Benchmark URI -> the prefixed name the TTL uses, as bytes. None for a literal."""
    for namespace, prefix in PREFIX.items():
        if uri.startswith(namespace):
            return (prefix + uri[len(namespace):]).encode()
    return None


def load_benchmark():
    """Entity pool and supporting triples of all three splits, in the TTL's prefixed-name form."""
    csv.field_size_limit(sys.maxsize)
    pool, support, seen = set(), set(), set()
    for split in ("train", "validation", "test"):
        with open(QA / f"YAGO_{split}.csv", newline="") as f:
            for row in csv.DictReader(f):
                facts = [tuple(map(pname, t)) for t in json.loads(row["supporting_facts_uri"])]
                support.update(t for t in facts if None not in t)
                if hash(row["subgraph"]) not in seen:  # questions share subgraphs; parse each once
                    seen.add(hash(row["subgraph"]))
                    facts += [tuple(map(pname, t)) for t in json.loads(row["subgraph"])]
                for s, _, o in facts:
                    pool.update(x for x in (s, o) if x)
    return pool, support


def keep(line, pool):
    """Prefix lines and facts about a pool entity, minus literals in a non-English language."""
    if line.startswith(b"@"):
        return True
    if line.partition(b"\t")[0] not in pool:
        return False
    parts = line.split(b"\t")
    if len(parts) > 2 and parts[1] == b"schema:mainEntityOfPage":  # one Wikipedia URL per language
        return parts[2].startswith(b'"https://en.wikipedia.org/')
    tag = parts[2].rpartition(b'"')[2] if len(parts) > 2 else b""  # '@en', '@de', '^^xsd:..' or ''
    return not tag.startswith(b"@") or tag == b"@en" or tag.startswith(b"@en-")


def self_test():
    pool = {b"yago:Belgium"}
    assert keep(b'yago:Belgium\trdfs:label\t"Belgium"@en\t.\n', pool)
    assert keep(b'yago:Belgium\trdfs:label\t"Belgium"@en-gb\t.\n', pool)
    assert not keep(b'yago:Belgium\trdfs:label\t"Belgien"@de\t.\n', pool)
    assert keep(b'yago:Belgium\trdfs:comment\t"says \\"@de\\" here"@en\t.\n', pool)
    assert keep(b'yago:Belgium\tyago:populationNumber\t"+11584008"^^xsd:decimal\t.\n', pool)
    assert keep(b'yago:Belgium\tschema:mainEntityOfPage\t"https://en.wikipedia.org/wiki/Belgium"^^xsd:anyURI\t.\n', pool)
    assert not keep(b'yago:Belgium\tschema:mainEntityOfPage\t"https://tt.wikipedia.org/wiki/X"^^xsd:anyURI\t.\n', pool)
    assert keep(b"yago:Belgium\tyago:capital\tyago:Brussels\t.\n", pool)  # object outside the pool stays
    assert not keep(b"yago:France\tyago:neighbors\tyago:Belgium\t.\n", pool)  # subject outside does not
    assert keep(b"@prefix yago: <http://yago-knowledge.org/resource/> .\n", pool)
    assert not keep(b"\n", pool)
    assert pname("http://schema.org/memberOf") == b"schema:memberOf" and pname("1996") is None


def main(max_lines=None):
    self_test()
    pool, support = load_benchmark()
    print(f"benchmark: {len(pool):,} entities, {len(support):,} supporting triples", flush=True)
    OUT.mkdir(exist_ok=True)
    found, supported = set(), set()
    with zipfile.ZipFile(ZIP) as z:
        missing = set(FILTERED + WHOLE) - set(z.namelist())
        assert not missing, f"not in {ZIP.name}: {missing}"  # fail now, not hours in
        for name in WHOLE:
            (OUT / name).write_bytes(z.read(name))
        for name in FILTERED:
            part = OUT / (name + ".part")
            kept = 0
            with z.open(name) as src, open(part, "wb") as dst:
                for n, line in enumerate(io.BufferedReader(src, 1 << 20), 1):
                    if keep(line, pool):
                        dst.write(line)
                        kept += 1
                        triple = tuple(line.split(b"\t")[:3])
                        found.add(triple[0])
                        if triple in support:
                            supported.add(triple)
                    if n % 50_000_000 == 0:
                        print(f"{name}: {n:,} lines read, {kept:,} kept", flush=True)
                    if n == max_lines:
                        break
            print(f"{name}: done, {n:,} lines read, {kept:,} kept", flush=True)
            if max_lines is None:  # a smoke test leaves *.part so it cannot pass for a full run
                part.rename(OUT / name)
    found &= pool  # drops the @prefix lines
    print(f"entities found as a subject: {len(found):,} of {len(pool):,} ({len(found) / len(pool):.1%})")
    print(f"supporting triples found:    {len(supported):,} of {len(support):,} ({len(supported) / len(support):.1%})")
    (OUT / "missing_entities.txt").write_bytes(b"\n".join(sorted(pool - found)) + b"\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)

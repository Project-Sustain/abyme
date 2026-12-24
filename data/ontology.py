'''
Ontology RDF -> cached Polars triples, the (child, parent) hierarchy ConceptBoxes trains on, and concept text for baselines.
Caches live under <data_root>/cache/<name>/ and rebuild when a source file or the ontology config changes.
Prebuild one ontology from the repo root: python -m data.ontology configs/ontology/mesh.yaml <data_root>
'''
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import polars as pl
import torch
from omegaconf import OmegaConf

VERSION = 2  # bump when the hierarchy logic changes, so cached hierarchies rebuild

MESHV = "http://id.nlm.nih.gov/mesh/vocab#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
# One N-Triples statement. IRIs lose their angle brackets; blank nodes and literals keep their N-Triples form.
NT = r"^\s*(?:<(?P<s_iri>[^>]*)>|(?P<s>\S+))\s+<(?P<p>[^>]*)>\s+(?:<(?P<o_iri>[^>]*)>|(?P<o>.*?))\s*\.\s*$"
ESCAPE = re.compile(r"\\(?:u([0-9A-Fa-f]{4})|U([0-9A-Fa-f]{8})|(.))")
CONTROL = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f"}


def _plain(onto):
    return OmegaConf.to_container(onto, resolve=True) if OmegaConf.is_config(onto) else dict(onto)


def _key(onto, data_root, *extra):
    '''Hash of every source's (path, size, mtime) plus extra.'''
    stamps = [(s, (p := Path(data_root, s)).stat().st_size, p.stat().st_mtime_ns) for s in onto["sources"]]
    return hashlib.sha1(json.dumps([stamps, *extra], sort_keys=True).encode()).hexdigest()


def _cached(path, key, build):
    '''Runs build() unless path's .key file holds key. The key is written last, so a crashed build reruns.'''
    # shortcut: no lock, so two jobs building the same cache at once race; prebuild with __main__ before job arrays
    stamp = path.with_suffix(".key")
    if not (stamp.exists() and stamp.read_text() == key):
        path.parent.mkdir(parents=True, exist_ok=True)
        build()
        stamp.write_text(key)


def _unescape(s):
    '''Decodes N-Triples escapes. In IRIs only \\u and \\U occur: rapper writes every non-ASCII character that way.'''
    hit = s.str.contains(r"\\").fill_null(False)
    if not hit.any():
        return s
    char = lambda m: CONTROL.get(m[3], m[3]) if m[3] else chr(int(m[1] or m[2], 16))
    fixed = [ESCAPE.sub(char, v) for v in s.filter(hit)]
    return s.clone().scatter(hit.arg_true(), fixed)


def _lines(path):
    if path.suffix == ".nt":
        return pl.scan_lines(path)
    # shortcut: rapper's output is held in memory, fine for YAGO's 13 MB taxonomy; pipe to a temp file for GB-sized Turtle
    nt = subprocess.run(["rapper", "-q", "-g", "-o", "ntriples", str(path)], stdout=subprocess.PIPE, check=True).stdout
    return pl.scan_lines(nt)


def _parse(onto, data_root):
    '''Every source's statements as a LazyFrame [src, dest, relation_type]; unparseable lines get a null src.'''
    # shortcut: blank node labels are per file, so two sources reusing _:genid1 would merge; neither MeSH nor YAGO has any
    lines = pl.concat([_lines(Path(data_root, s)) for s in onto["sources"]])
    return (lines.filter(~pl.col("line").str.contains(r"^\s*(#|$)"))
            .select(pl.col("line").str.extract_groups(NT)).unnest("line")
            .with_columns(pl.col("s_iri", "p", "o_iri").map_batches(_unescape, pl.String, is_elementwise=True))
            .select(src=pl.coalesce("s_iri", "s"), dest=pl.coalesce("o_iri", "o"), relation_type="p"))


def triples(onto, data_root):
    '''All triples of the ontology's sources as [src, dest, relation_type], parsed once and cached as parquet.'''
    onto = _plain(onto)
    path = Path(data_root, "cache", onto["name"], "triples.parquet")

    def build():
        _parse(onto, data_root).sink_parquet(path)
        bad = pl.scan_parquet(path).select(pl.col("src").null_count()).collect().item()
        if bad:
            raise ValueError(f"{bad} lines of {onto['sources']} are not N-Triples statements")

    _cached(path, _key(onto, data_root), build)
    return pl.scan_parquet(path)


def _rel(t, *names):
    return t.filter(pl.col("relation_type").is_in([MESHV + n for n in names]))


def _edges(onto, t):
    '''(child, parent) IRI pairs: hier_predicates between two IRIs, plus the MeSH SCR leaves, minus the MeSH Y tree.'''
    iri = lambda c: ~pl.col(c).str.starts_with('"') & ~pl.col(c).str.starts_with("_:")
    h = t.filter(pl.col("relation_type").is_in(onto["hier_predicates"]) & iri("src") & iri("dest"))
    parts = [h.select(child="src", parent="dest")]
    if onto.get("scr_leaves"):
        # An SCR goes under every tree number of each descriptor it is preferredMappedTo, or mappedTo when it has no
        # preferred mapping; a mapping to a descriptor-qualifier pair counts as one to the pair's descriptor
        pref = _rel(t, "preferredMappedTo")
        maps = pl.concat([pref, _rel(t, "mappedTo").join(pref, on="src", how="anti")])
        pair = _rel(t, "hasDescriptor").select(dest="src", desc="dest")
        tree = _rel(t, "treeNumber").select(desc="src", parent="dest")
        parts.append(maps.join(pair, on="dest", how="left")
                     .select(child="src", desc=pl.coalesce("desc", "dest"))
                     .join(tree, on="desc").select("child", "parent"))
    # Qualifier tree numbers (MeSH's Y tree) are aspects attached to descriptors, not concepts; elsewhere a no-op
    qual = t.filter(pl.col("relation_type") == RDF_TYPE, pl.col("dest") == MESHV + "Qualifier").select("src")
    qual = _rel(t, "treeNumber").join(qual, on="src", how="semi").select(tn="dest")
    return (pl.concat(parts).join(qual, left_on="child", right_on="tn", how="anti")
            .join(qual, left_on="parent", right_on="tn", how="anti"))


def load_hierarchy(onto, data_root):
    '''
    (edges, concepts): edges is a LongTensor [2, E] of (child, parent) ids without self-loops or duplicates;
    concepts is [id, iri] over every node on an edge, row i having id i. IRIs are sorted, so ids are stable across builds.
    '''
    onto = _plain(onto)
    d = Path(data_root, "cache", onto["name"])

    def build():
        h = _edges(onto, triples(onto, data_root)).filter(pl.col("child") != pl.col("parent")).unique().collect()
        iris = pl.concat([h["child"], h["parent"]]).unique().sort()
        concepts = pl.DataFrame({"id": range(len(iris)), "iri": iris}, schema={"id": pl.Int64, "iri": pl.String})
        ids = h.select(pl.all().replace_strict(concepts["iri"], concepts["id"])).sort("child", "parent")
        torch.save(torch.from_numpy(ids.to_numpy().T.copy()), d / "hierarchy.pt")
        concepts.write_parquet(d / "concepts.parquet")

    _cached(d / "hierarchy.pt", _key(onto, data_root, VERSION, onto), build)
    return torch.load(d / "hierarchy.pt"), pl.read_parquet(d / "concepts.parquet")


def load_gold_map(onto, data_root):
    '''
    [db_id, concept_id] for resolving query gold ids. MeSH: a descriptor UI (D001234) maps to each of its tree numbers,
    an SCR UI (C012345) to its leaf. Other ontologies: a concept IRI maps to its id.
    '''
    onto = _plain(onto)
    _, concepts = load_hierarchy(onto, data_root)
    if onto["name"] != "mesh":
        return concepts.select(db_id="iri", concept_id="id")
    t = triples(onto, data_root)
    # An SCR's own IRI is its concept; one missing from concepts (scr_leaves off, or mapping nowhere) drops out in the join
    pairs = pl.concat([_rel(t, "treeNumber"), _rel(t, "preferredMappedTo", "mappedTo").with_columns(dest=pl.col("src"))])
    return (pairs.select(db_id=pl.col("src").str.extract(r"([^/]+)$"), iri="dest").join(concepts.lazy(), on="iri")
            .select("db_id", concept_id="id").unique().sort("db_id", "concept_id").collect())


def load_concept_text(onto, data_root):
    '''
    [db_id, name, synonyms, definition, concept_ids]: the text a linking baseline indexes, one row per id in
    load_gold_map. Rank these rows, not concepts: a MeSH descriptor's tree numbers all share its text. definition is a
    descriptor's scope note or an SCR's shorter note, null where MeSH has neither.
    '''
    onto = _plain(onto)
    if onto["name"] != "mesh":
        raise NotImplementedError(f"{onto['name']}'s sources have no concept names")
    t = triples(onto, data_root)
    ids = (load_gold_map(onto, data_root).lazy().group_by("db_id").agg(concept_ids=pl.col("concept_id").sort())
           .with_columns(src=pl.lit("http://id.nlm.nih.gov/mesh/2025/") + pl.col("db_id")))
    # A few descriptors also have labels in other languages
    en = (t.filter(pl.col("dest").str.ends_with('"@en'))
          .with_columns(pl.col("dest").str.slice(1).str.strip_suffix('"@en')
                        .map_batches(_unescape, pl.String, is_elementwise=True)))
    # A record's names sit three links down: record -> MeSH concepts -> terms -> strings
    terms = (_rel(t, "preferredConcept", "concept").select("src", c="dest")
             .join(_rel(t, "preferredTerm", "term").select(c="src", term="dest"), on="c")
             .join(_rel(en, "prefLabel", "altLabel").select(term="src", synonyms="dest"), on="term")
             .group_by("src").agg(pl.col("synonyms").unique().sort()))
    scope = (_rel(t, "preferredConcept").select("src", c="dest")
             .join(_rel(en, "scopeNote").select(c="src", scope="dest"), on="c").select("src", "scope"))
    label = en.filter(pl.col("relation_type") == RDFS_LABEL).select("src", name="dest")
    return (ids.join(label, on="src", how="left").join(terms, on="src", how="left").join(scope, on="src", how="left")
            .join(_rel(en, "note").select("src", note="dest"), on="src", how="left")
            .with_columns(pl.col("synonyms").fill_null(pl.lit([], pl.List(pl.String))))
            .select("db_id", "name", pl.col("synonyms").list.set_difference(pl.concat_list("name")).list.sort(),
                    pl.coalesce("scope", "note").alias("definition"), "concept_ids")
            .sort("db_id").collect())


if __name__ == "__main__":
    onto = OmegaConf.load(sys.argv[1])
    edges, concepts = load_hierarchy(onto, sys.argv[2])
    print(f"{onto.name}: {len(concepts)} concepts, {edges.shape[1]} edges")

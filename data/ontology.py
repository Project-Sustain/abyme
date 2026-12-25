'''
Ontology RDF -> cached Polars triples, and from them the (child, parent) hierarchy, the graph of
all edges for graph baselines, and the concept lookup table with the text and gold ids linking baselines need.
configs/ontology/<ontology>.yaml says which predicates mean what; its adapter, if any, overrides edges() and records().
Caches live under <data_root>/cache/<name>/ and rebuild when a source file or the ontology config changes.
Build one artifact from the repo root: python -m data.ontology <step> <ontology>, e.g. load_hierarchy mesh
'''
import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import polars as pl
import torch
from omegaconf import OmegaConf

VERSION = 4  # bump when the parser, an adapter or a derived artifact's logic changes, so every cache rebuilds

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
    # shortcut: blank node labels are per file, so sources sharing _:genid1 would merge; only AgroVoc (one file) has any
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

    _cached(path, _key(onto, data_root, VERSION), build)
    return pl.scan_parquet(path)


def iri(onto, curie):
    '''skos:broader -> http://www.w3.org/2004/02/skos/core#broader, by the config's prefixes.'''
    prefix, name = curie.strip().split(":")
    return onto["prefixes"][prefix] + name


def rel(onto, t, *curies):
    return t.filter(pl.col("relation_type").is_in([iri(onto, c) for c in curies]))


def edges(onto, t):
    '''(child, parent) IRI pairs: hier_predicates between two IRIs. An adapter may override this.'''
    named = lambda c: ~pl.col(c).str.starts_with('"') & ~pl.col(c).str.starts_with("_:")
    return (rel(onto, t, *onto["hier_predicates"]).filter(named("src"), named("dest"))
            .select(child="src", parent="dest"))


def records(onto, t):
    '''[iri, src]: src is the node carrying concept iri's id and text, here itself. An adapter may override this.'''
    return edges(onto, t).select(iri=pl.concat_list("child", "parent")).explode("iri").unique().with_columns(src="iri")


def _adapter(onto):
    return importlib.import_module(onto.get("adapter", __name__))


def load_hierarchy(onto, data_root):
    '''
    (edges, concepts): edges is a LongTensor [2, E] of (child, parent) ids without self-loops or duplicates;
    concepts is [id, iri] over every node on an edge, row i having id i. IRIs are sorted, so ids are stable across builds.
    '''
    onto = _plain(onto)
    d = Path(data_root, "cache", onto["name"])

    def build():
        h = _adapter(onto).edges(onto, triples(onto, data_root))
        h = h.filter(pl.col("child") != pl.col("parent")).unique().collect()
        iris = pl.concat([h["child"], h["parent"]]).unique().sort()
        concepts = pl.DataFrame({"id": range(len(iris)), "iri": iris}, schema={"id": pl.Int64, "iri": pl.String})
        ids = h.select(pl.all().replace_strict(concepts["iri"], concepts["id"])).sort("child", "parent")
        torch.save(torch.from_numpy(ids.to_numpy().T.copy()), d / "hierarchy.pt")
        concepts.write_parquet(d / "concepts.parquet")

    _cached(d / "hierarchy.pt", _key(onto, data_root, VERSION, onto), build)
    return torch.load(d / "hierarchy.pt"), pl.read_parquet(d / "concepts.parquet")


def load_graph(onto, data_root):
    '''
    (edges, nodes, relations) for graph baselines: every distinct triple whose tail is not a literal. edges is a
    sorted LongTensor [3, E] of (src, dest, relation) ids, so edges[:2] is a PyG edge_index and edges[2] its edge_type;
    nodes and relations are [id, iri] pairs. Hierarchy concepts keep their load_hierarchy ids and the other nodes follow,
    sorted by IRI. Hierarchy edges that no hier_predicates triple states (MeSH's SCR leaves) are added as the last
    relation, derived_parent, so graph baselines see every parent the boxes train on.
    '''
    onto = _plain(onto)
    d = Path(data_root, "cache", onto["name"])

    def build():
        t = triples(onto, data_root).filter(~pl.col("dest").str.starts_with('"'))
        hierarchy, concepts = load_hierarchy(onto, data_root)
        ids = lambda iris, start: (iris.unique().sort("iri").with_row_index("id", start)
                                   .with_columns(pl.col("id").cast(pl.Int64)).collect(engine="streaming"))
        
        rest = pl.concat([t.select(iri="src"), t.select(iri="dest")]).join(concepts.lazy(), on="iri", how="anti")
        nodes = pl.concat([concepts, ids(rest, len(concepts))])
        relations = ids(t.select(iri="relation_type"), 0)
        
        for col, table in {"src": nodes, "dest": nodes, "relation_type": relations}.items():
            t = t.join(table.lazy().select(pl.col("iri").alias(col), pl.col("id").alias(f"{col}_id")), on=col).drop(col)
        
        e = t.select("src_id", "dest_id", "relation_type_id").unique().collect(engine="streaming")
        hier = relations.filter(pl.col("iri").is_in([iri(onto, c) for c in onto["hier_predicates"]]))["id"]
        stated = e.filter(pl.col("relation_type_id").is_in(hier.implode()))
        derived = (pl.DataFrame(hierarchy.T.numpy(), schema=["src_id", "dest_id"])
                   .join(stated, on=["src_id", "dest_id"], how="anti")
                   .with_columns(relation_type_id=pl.lit(len(relations), pl.Int64)))
        
        if len(derived):
            relations = pl.concat([relations, pl.DataFrame({"id": [len(relations)], "iri": ["derived_parent"]})])
        
        e = pl.concat([e, derived]).sort(pl.all())
        torch.save(torch.from_numpy(e.to_numpy().T.copy()), d / "graph.pt")
        nodes.write_parquet(d / "nodes.parquet")
        relations.write_parquet(d / "relations.parquet")

    _cached(d / "graph.pt", _key(onto, data_root, VERSION, onto), build)
    return torch.load(d / "graph.pt"), pl.read_parquet(d / "nodes.parquet"), pl.read_parquet(d / "relations.parquet")


def _english(onto, t, src, paths):
    '''[src, path, value]: the English literals, unescaped, that each property path (by its index) reaches from src.'''
    out = [pl.LazyFrame(schema={"src": pl.String, "path": pl.Int32, "value": pl.String})]
    for i, path in enumerate(paths):
        ends = src.lazy().select("src", dest="src")
        for step in path.split("/"):
            hop = rel(onto, t, *step.split("|")).select(dest="src", to="dest")
            ends = ends.join(hop, on="dest").select("src", dest="to")
        out.append(ends.filter(pl.col("dest").str.ends_with('"@en'))
                   .select("src", path=pl.lit(i, pl.Int32), value=pl.col("dest").str.slice(1).str.strip_suffix('"@en')
                           .map_batches(_unescape, pl.String, is_elementwise=True)))
    return pl.concat(out)


def load_lookup(onto, data_root):
    '''
    [id, iri, db_id, name, synonyms, definition], one row per concept in id order. 
    db_id is the id query sets use: the local name of the concept's record. 
    name, synonyms, and definition are the text edges defined in the ontology's config. 
    name and definition collect the shortest of their corresponding entries,
    all synonyms are stored as a list.
    '''
    onto = _plain(onto)
    path = Path(data_root, "cache", onto["name"], "lookup.parquet")

    def build():
        t = triples(onto, data_root)
        _, concepts = load_hierarchy(onto, data_root)
        ids = (concepts.lazy().join(_adapter(onto).records(onto, t), on="iri", how="left")
               .with_columns(db_id=pl.col("src").str.extract(r"([^/#]+)$")).collect())
        
        if ids["id"].is_duplicated().any():
            raise ValueError(f"{onto['name']}: concepts with several records: {ids.filter(ids['id'].is_duplicated())}")
        
        src = ids.select("src", "db_id").drop_nulls("src").unique()
        if src["db_id"].is_duplicated().any():
            raise ValueError(f"{onto['name']}: records sharing a db_id: {src.filter(src['db_id'].is_duplicated())}")
        
        text = {k: _english(onto, t, src, onto.get("text", {}).get(k, [])) for k in ("name", "synonyms", "definition")}
        first = lambda k: text[k].group_by("src").agg(pl.col("value").sort_by("path", "value").first())
        name, definition = first("name"), first("definition").rename({"value": "definition"})
        
        synonyms = (pl.concat([text["name"], text["synonyms"]]).join(name, on=["src", "value"], how="anti")
                    .group_by("src").agg(synonyms=pl.col("value").unique().sort()))
        
        (ids.lazy().join(name.rename({"value": "name"}), on="src", how="left").join(synonyms, on="src", how="left")
         .join(definition, on="src", how="left").with_columns(pl.col("synonyms").fill_null([]))
         .select("id", "iri", "db_id", "name", "synonyms", "definition").sort("id").collect().write_parquet(path))

    _cached(path, _key(onto, data_root, VERSION, onto), build)
    return pl.read_parquet(path)


def load_gold_map(onto, data_root):
    '''
    [db_id, concept_id] for resolving query gold ids. 
    For MeSH, specifically, since descriptors can live at different positions in different trees, we give a descriptor a row per tree number.
    '''
    return (load_lookup(onto, data_root).select("db_id", concept_id="id").drop_nulls("db_id")
            .sort("db_id", "concept_id"))


def load_concept_text(onto, data_root):
    '''
    Each concept ID from load_gold_map gets transformed into a DataFrame row with columns:
    [db_id, name, synonyms, definition, concept_ids]
    '''
    lookup = load_lookup(onto, data_root)
    if lookup["name"].is_null().all():
        raise ValueError(f"no {onto['name']} concept has a name: check the config's text paths and sources")
    return (lookup.drop_nulls("db_id").group_by("db_id")
            .agg(pl.first("name", "synonyms", "definition"), concept_ids=pl.col("id").sort()).sort("db_id"))


if __name__ == "__main__":
    steps = [triples, load_hierarchy, load_graph, load_lookup, load_gold_map, load_concept_text]
    steps = {f.__name__: f for f in steps}

    if len(sys.argv) != 3 or sys.argv[1] not in steps:
        sys.exit(f"usage: python -m data.ontology {{{','.join(steps)}}} <ontology>")
    
    out = steps[sys.argv[1]](OmegaConf.load(f"configs/ontology/{sys.argv[2]}.yaml"),
                             OmegaConf.load("configs/train.yaml").data_root)
    
    for x in out if isinstance(out, tuple) else [out]:
        print(x.select(pl.len()).collect() if isinstance(x, pl.LazyFrame) else x.shape if torch.is_tensor(x) else x)

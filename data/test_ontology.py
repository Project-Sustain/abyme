'''
Plain asserts for data/ontology.py and data/mesh.py on tiny inline fixtures, read with the real configs (needs rapper,
not the real data).
Run from abyme/: env -u PYTHONPATH $ROOT/envs/abyme/bin/python -B -m data.test_ontology
'''
import os
import tempfile
from pathlib import Path

import polars as pl
import torch
from omegaconf import OmegaConf

import data.ontology as O

# The year is not the real file's, so nothing may depend on it
M, V = "http://id.nlm.nih.gov/mesh/1999/", "http://id.nlm.nih.gov/mesh/vocab#"
Y, RDFS = "http://yago-knowledge.org/resource/", "http://www.w3.org/2000/01/rdf-schema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

# A01 -> {A01.111 -> A01.111.5, A01.222}; D001 sits at A01.111 and A01.222, D002 at A01.111.5, D003 nowhere.
# C001 maps to D001 (its mappedTo is ignored); C002 to D002 directly and through a descriptor-qualifier pair; C003 to
# D003 (so maps nowhere); C004 has only a mappedTo, to D002's pair. Qualifiers Q01, Q02 sit at Y01 -> Y01.010.
# A01.111.5's edge repeats (tab-separated) and A01.222 has a self-loop.
# Text: D001's preferred concept M1 (scope note, term T1) and second concept M2 (term T2); C001's M3 has T3 and a note.
MESH = f'''# a comment, then a blank line

<{M}A01.111> <{V}parentTreeNumber> <{M}A01> .
<{M}A01.222> <{V}parentTreeNumber> <{M}A01> .
<{M}A01.111.5> <{V}parentTreeNumber> <{M}A01.111> .
<{M}A01.111.5>\t<{V}parentTreeNumber>\t<{M}A01.111>\t.
<{M}A01.222> <{V}parentTreeNumber> <{M}A01.222> .
<{M}D001> <{V}treeNumber> <{M}A01.111> .
<{M}D001> <{V}treeNumber> <{M}A01.222> .
<{M}D002> <{V}treeNumber> <{M}A01.111.5> .
<{M}D001> <{RDFS}label> "Body \\"Regions\\" . of things."@en .
<{M}D001> <{V}dateCreated> "1999-01-01"^^<http://www.w3.org/2001/XMLSchema#date> .
<{M}D002Q01> <{V}hasDescriptor> <{M}D002> .
<{M}C001> <{V}preferredMappedTo> <{M}D001> .
<{M}C002> <{V}preferredMappedTo> <{M}D002Q01> .
<{M}C002> <{V}preferredMappedTo> <{M}D002> .
<{M}C003> <{V}preferredMappedTo> <{M}D003> .
<{M}C001> <{V}mappedTo> <{M}D002Q01> .
<{M}C004> <{V}mappedTo> <{M}D002Q01> .
<{M}Q01> <{RDF}type> <{V}Qualifier> .
<{M}Q02> <{RDF}type> <{V}Qualifier> .
<{M}Q01> <{V}treeNumber> <{M}Y01> .
<{M}Q02> <{V}treeNumber> <{M}Y01.010> .
<{M}Y01.010> <{V}parentTreeNumber> <{M}Y01> .
_:b0 <{RDFS}label> "Caf\\u00E9" .
<{M}D001> <{RDFS}label> "Cuerpo"@es .
<{M}D001> <{V}preferredConcept> <{M}M1> .
<{M}D001> <{V}concept> <{M}M2> .
<{M}M1> <{V}scopeNote> "Tab\\there, a \\\\ and \\u00E9."@en .
<{M}M2> <{V}scopeNote> "Not the preferred concept's note."@en .
<{M}M1> <{V}preferredTerm> <{M}T1> .
<{M}M2> <{V}term> <{M}T2> .
<{M}T1> <{V}prefLabel> "Body \\"Regions\\" . of things."@en .
<{M}T1> <{V}altLabel> "Regions, Body"@en .
<{M}T2> <{V}prefLabel> "Anatomy"@en .
<{M}T2> <{V}altLabel> "Anatom\\u00EDa"@es .
<{M}D002> <{RDFS}label> "Arm"@en .
<{M}C001> <{RDFS}label> "acid"@en .
<{M}C001> <{V}note> "structure given"@en .
<{M}C001> <{V}preferredConcept> <{M}M3> .
<{M}M3> <{V}preferredTerm> <{M}T3> .
<{M}T3> <{V}prefLabel> "acid"@en .
'''
# Dog -> {Animal, Pet, a blank-node restriction}; Animal, Pet, Café -> Thing. rapper escapes the é in Café's IRI.
# Dog has two English labels, so the smaller is its name; Café has no English one.
YAGO = '''@prefix y: <http://yago-knowledge.org/resource/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix schema: <http://schema.org/> .
y:Café rdfs:subClassOf y:Thing ; rdfs:label "Café"@fr .
y:Dog rdfs:subClassOf y:Animal , y:Pet , [ owl:onProperty y:p ] .
y:Dog rdfs:label "dog"@en , "canine"@en ; schema:alternateName "hound"@en ; rdfs:comment "Barks."@en .
y:Animal rdfs:subClassOf y:Thing .
y:Pet rdfs:subClassOf y:Thing ; owl:disjointWith y:Café .
'''
# maize -> cereals. Labels and definitions are nodes; cereals has only a scope note, maize's loses to its definition.
AGROVOC = '''@prefix a: <http://aims.fao.org/aos/agrovoc/> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xl: <http://www.w3.org/2008/05/skos-xl#> .
a:c_1 skos:broader a:c_2 ; xl:prefLabel a:xl_1 , a:xl_2 ; xl:altLabel a:xl_3 , a:xl_4 .
a:c_1 skos:definition a:xDef_1 ; skos:scopeNote "Not the forage."@en .
a:c_2 xl:prefLabel a:xl_5 ; skos:scopeNote "Use for grain crops."@en , "Pour les grains."@fr .
a:xl_1 xl:literalForm "maize"@en .
a:xl_2 xl:literalForm "ma\u00EFs"@fr .
a:xl_3 xl:literalForm "corn"@en .
a:xl_4 xl:literalForm "bl\u00E9 de Turquie"@fr .
a:xl_5 xl:literalForm "cereals"@en .
a:xDef_1 rdf:value "A cereal."@en , "Une c\u00E9r\u00E9ale."@fr .
'''

# The real configs with the fixtures as sources, so their CURIEs must expand to the fixtures' full IRIs
mesh, yago, agrovoc = (OmegaConf.to_container(OmegaConf.load(f"configs/ontology/{n}.yaml")) | {"sources": [s]}
                       for n, s in [("mesh", "m.nt"), ("yago", "y.ttl"), ("agrovoc", "a.ttl")])


def raises(error, f, *args):
    try:
        f(*args)
    except error:
        return True


assert raises(KeyError, O.iri, mesh, "skos:broader")

# Count rebuilds
calls = {"parse": 0, "edges": 0}
parse, edges_of = O._parse, O.edges
O._parse = lambda *a: calls.update(parse=calls["parse"] + 1) or parse(*a)
O.edges = lambda *a: calls.update(edges=calls["edges"] + 1) or edges_of(*a)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "m.nt").write_text(MESH)
    (root / "y.ttl").write_text(YAGO)
    (root / "a.ttl").write_text(AGROVOC)

    # N-Triples: comments and blank lines skipped, IRIs unbracketed, literals and blank nodes verbatim
    t = O.triples(OmegaConf.create(mesh), root).collect()
    assert t.columns == ["src", "dest", "relation_type"] and t.height == 40
    labels = t.filter(pl.col("src") == M + "D001", pl.col("relation_type") == RDFS + "label")["dest"]
    assert '"Body \\"Regions\\" . of things."@en' in labels
    assert '"1999-01-01"^^<http://www.w3.org/2001/XMLSchema#date>' in t["dest"]
    assert t.filter(pl.col("src") == "_:b0")["dest"].item() == '"Caf\\u00E9"'

    # Hierarchy: duplicate and self-loop dropped, SCRs under every tree number of their descriptors, C003 and the
    # Y tree absent; the gold map has no qualifier UIs
    edges, concepts = O.load_hierarchy(mesh, root)
    assert concepts["iri"].to_list() == [M + c for c in ["A01", "A01.111", "A01.111.5", "A01.222", "C001", "C002", "C004"]]
    assert concepts["id"].to_list() == list(range(7)) and edges.dtype == torch.long
    assert edges.tolist() == [[1, 2, 3, 4, 4, 5, 6], [0, 1, 0, 1, 3, 2, 2]]
    gold = O.load_gold_map(mesh, root)
    assert gold.rows() == [("C001", 4), ("C002", 5), ("C004", 6), ("D001", 1), ("D001", 3), ("D002", 2)]

    # Concept text: English only, escapes decoded, names from every MeSH concept of a record, the definition from its
    # preferred one or an SCR's note; every gold id has a row, even with no text
    text = O.load_concept_text(mesh, root)
    assert text.columns == ["db_id", "name", "synonyms", "definition", "concept_ids"]
    assert text.filter(pl.col("db_id") != "C002", pl.col("db_id") != "C004").rows() == [
        ("C001", "acid", [], "structure given", [4]),
        ("D001", 'Body "Regions" . of things.', ["Anatomy", "Regions, Body"], "Tab\there, a \\ and é.", [1, 3]),
        ("D002", "Arm", [], None, [2])], text.rows()
    assert text["db_id"].to_list() == ["C001", "C002", "C004", "D001", "D002"]

    # The lookup has a row per concept, a descriptor's tree numbers repeating its text; A01 is nobody's tree number
    lookup = O.load_lookup(mesh, root)
    assert lookup.columns == ["id", "iri", "db_id", "name", "synonyms", "definition"]
    assert lookup.select("id", "iri").equals(concepts)
    assert lookup["db_id"].to_list() == [None, "D001", "D002", "D001", "C001", "C002", "C004"]
    assert lookup.row(0)[2:] == (None, None, [], None) and lookup.row(1)[2:] == lookup.row(3)[2:]

    # Graph: every distinct non-literal statement, the self-loop included, plus the SCR leaves as derived_parent, the
    # last relation; concepts keep their ids
    e, nodes, relations = O.load_graph(mesh, root)
    stated = {r for r in t.rows() if not r[1].startswith('"')}
    derived = {(M + c, M + p, "derived_parent") for c, p in [("C001", "A01.111"), ("C001", "A01.222"),
                                                             ("C002", "A01.111.5"), ("C004", "A01.111.5")]}
    names, rels = nodes["iri"].to_list(), relations["iri"].to_list()
    assert e.dtype == torch.long and e.shape == (3, 29) and len(stated) == 25
    assert {(names[s], names[d], rels[r]) for s, d, r in e.T.tolist()} == stated | derived
    assert nodes.head(7).equals(concepts) and nodes["id"].to_list() == list(range(len(nodes)))
    assert names[7:] == sorted(names[7:]) and rels[:-1] == sorted(rels[:-1]) and e.T.tolist() == sorted(e.T.tolist())

    # Cache reuse: nothing reparsed or rebuilt, and the artifacts above shared one hierarchy
    O.load_hierarchy(mesh, root)
    assert calls == {"parse": 1, "edges": 1}, calls

    # A setting change rebuilds the hierarchy but doesn't reparse; SCRs then leave the hierarchy and the gold map
    edges, concepts = O.load_hierarchy(dict(mesh, scr_leaves=False), root)
    assert calls == {"parse": 1, "edges": 2} and edges.tolist() == [[1, 2, 3], [0, 1, 0]]
    assert O.load_gold_map(dict(mesh, scr_leaves=False), root).rows() == [("D001", 1), ("D001", 3), ("D002", 2)]

    # A touched source reparses
    os.utime(root / "m.nt", ns=(0, 0))
    O.triples(mesh, root)
    assert calls["parse"] == 2

    # Turtle through rapper: the blank-node parent and literals drop out, the escaped é comes back
    edges, concepts = O.load_hierarchy(yago, root)
    assert concepts["iri"].to_list() == [Y + c for c in ["Animal", "Café", "Dog", "Pet", "Thing"]]
    assert edges.tolist() == [[0, 1, 2, 2, 3], [4, 4, 0, 3, 4]]
    assert O.triples(yago, root).filter(pl.col("relation_type").str.ends_with("disjointWith")).collect().height == 1
    assert O.load_gold_map(yago, root).rows()[1] == ("Café", 1)
    text = O.load_concept_text(yago, root).rows()
    assert text[1:3] == [("Café", None, [], None, [1]), ("Dog", "canine", ["dog", "hound"], "Barks.", [2])], text

    # Every YAGO parent is stated, so nothing is derived
    assert "derived_parent" not in O.load_graph(yago, root)[2]["iri"]

    # SKOS-XL text, with no adapter
    assert O.load_lookup(agrovoc, root).select("db_id", "name", "synonyms", "definition").rows() == [
        ("c_1", "maize", ["corn"], "A cereal."), ("c_2", "cereals", [], "Use for grain crops.")]

    # Without a text block concepts still have ids, but no text to index
    bare = {k: v for k, v in yago.items() if k != "text"}
    assert O.load_lookup(bare, root).row(2)[2:] == ("Dog", None, [], None)
    assert raises(ValueError, O.load_concept_text, bare, root)

    # Two records with one local name, or one concept with two records, fail instead of merging
    (root / "clash.nt").write_text(f"<{Y}Person> <{RDFS}subClassOf> <http://schema.org/Person> .\n")
    assert raises(ValueError, O.load_lookup, dict(yago, name="clash", sources=["clash.nt"]), root)
    (root / "two.nt").write_text(MESH + f"<{M}D009> <{V}treeNumber> <{M}A01.111> .\n")
    assert raises(ValueError, O.load_lookup, dict(mesh, name="two", sources=["two.nt"]), root)

    # A line that isn't a statement fails the build instead of turning into a null row
    (root / "bad.nt").write_text(f"<{M}A01> <{V}x> <{M}A02> .\nnot a triple\n")
    assert raises(ValueError, O.triples, dict(mesh, name="bad", sources=["bad.nt"]), root)

print("ok")

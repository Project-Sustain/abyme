'''
Plain asserts for data/ontology.py and data/queries.py on tiny inline fixtures (needs rapper, not the real data).
Run from abyme/: env -u PYTHONPATH $ROOT/envs/abyme/bin/python -B -m data.test_ontology
'''
import os
import tempfile
from pathlib import Path

import polars as pl
import torch
from omegaconf import OmegaConf

import data.ontology as O
from data.queries import load_bigbio_kb

M, V = "http://id.nlm.nih.gov/mesh/2025/", O.MESHV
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
YAGO = '''@prefix y: <http://yago-knowledge.org/resource/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
y:Café rdfs:subClassOf y:Thing ; rdfs:label "Café"@fr .
y:Dog rdfs:subClassOf y:Animal , y:Pet , [ owl:onProperty y:p ] .
y:Animal rdfs:subClassOf y:Thing .
y:Pet rdfs:subClassOf y:Thing ; owl:disjointWith y:Café .
'''

mesh = dict(name="mesh", sources=["m.nt"], hier_predicates=[V + "parentTreeNumber"], scr_leaves=True)
yago = dict(name="yago", sources=["y.ttl"], hier_predicates=[RDFS + "subClassOf"])

# The real configs parse to the IRIs the code expects
assert OmegaConf.load("configs/ontology/mesh.yaml").hier_predicates == mesh["hier_predicates"]
assert OmegaConf.load("configs/ontology/yago.yaml").hier_predicates == yago["hier_predicates"]

# Count rebuilds
calls = {"parse": 0, "edges": 0}
parse, edges_of = O._parse, O._edges
O._parse = lambda *a: calls.update(parse=calls["parse"] + 1) or parse(*a)
O._edges = lambda *a: calls.update(edges=calls["edges"] + 1) or edges_of(*a)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "m.nt").write_text(MESH)
    (root / "y.ttl").write_text(YAGO)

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
    try:
        O.load_concept_text(yago, root)
        raise AssertionError("YAGO has no concept text")
    except NotImplementedError:
        pass

    # Cache reuse: nothing reparsed or rebuilt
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
    assert O.load_gold_map(yago, root).rows()[1] == (Y + "Café", 1)

    # A line that isn't a statement fails the build instead of turning into a null row
    (root / "bad.nt").write_text(f"<{M}A01> <{V}x> <{M}A02> .\nnot a triple\n")
    try:
        O.triples(dict(mesh, name="bad", sources=["bad.nt"]), root)
        raise AssertionError("malformed line not caught")
    except ValueError:
        pass

    # bigbio_kb: a mention per gold id with its context, unmapped ids and missing normalizations kept with no concepts.
    # The é before the last mentions checks that offsets count characters, not bytes
    norm = lambda *ids: [{"db_name": "MESH", "db_id": i} for i in ids]
    doc = "x end-stage and liver é y z."
    passages = [dict(id="p1", type="title", text=[doc[:15]], offsets=[[0, 15]]),
                dict(id="p2", type="abstract", text=[doc[16:]], offsets=[[16, len(doc)]])]
    ents = [dict(id="e1", type="Chemical", text=["x"], offsets=[[0, 1]], normalized=norm("D001")),
            dict(id="e2", type="Disease", text=["end-stage", "liver"], offsets=[[2, 11], [16, 21]],
                 normalized=norm("D002", "C002")),
            dict(id="e3", type="Disease", text=["y"], offsets=[[24, 25]], normalized=norm("-1")),
            dict(id="e4", type="Chemical", text=["z"], offsets=[[26, 27]], normalized=[])]
    split = lambda ents: pl.DataFrame([dict(id="0", document_id="d1", passages=passages, entities=ents)])
    split(ents).write_parquet(root / "q.parquet")
    q = load_bigbio_kb(root / "q.parquet", O.load_gold_map(mesh, root))
    assert q.columns == ["document_id", "mention_id", "left", "text", "right", "offsets", "type", "db_id", "concept_ids"]
    assert q.select("mention_id", "left", "text", "right", "db_id", "concept_ids").rows() == [
        ("e1", "", "x", doc[1:], "D001", [1, 3]),
        ("e2", "x ", "end-stage liver", " é y z.", "D002", [2]), ("e2", "x ", "end-stage liver", " é y z.", "C002", [5]),
        ("e3", doc[:24], "y", " z.", "-1", []), ("e4", doc[:26], "z", ".", None, [])], q.rows()

    # Offsets that miss their text fail instead of giving the wrong context
    split([dict(ents[0], offsets=[[1, 2]])]).write_parquet(root / "q.parquet")
    try:
        load_bigbio_kb(root / "q.parquet", O.load_gold_map(mesh, root))
        raise AssertionError("misaligned offsets not caught")
    except ValueError:
        pass

print("ok")

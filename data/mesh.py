'''
MeSH's steps for data/ontology.py. Its hierarchy links tree numbers, so those are the concepts: a descriptor at several
places in the trees is several concepts, sharing the descriptor's id and text.
'''
import polars as pl

from data import ontology
from data.ontology import iri, rel


def edges(onto, t):
    '''The generic edges, plus the SCR leaves if scr_leaves is on, minus the qualifiers' Y tree.'''
    parts = [ontology.edges(onto, t)]
    if onto.get("scr_leaves"):
        # An SCR goes under every tree number of each descriptor it is preferredMappedTo, or mappedTo when it has no
        # preferred mapping; a mapping to a descriptor-qualifier pair counts as one to the pair's descriptor
        pref = rel(onto, t, "mesh:preferredMappedTo")
        maps = pl.concat([pref, rel(onto, t, "mesh:mappedTo").join(pref, on="src", how="anti")])
        pair = rel(onto, t, "mesh:hasDescriptor").select(dest="src", desc="dest")
        tree = rel(onto, t, "mesh:treeNumber").select(desc="src", parent="dest")
        parts.append(maps.join(pair, on="dest", how="left")
                     .select(child="src", desc=pl.coalesce("desc", "dest"))
                     .join(tree, on="desc").select("child", "parent"))
    # Qualifier tree numbers (the Y tree) are aspects attached to descriptors, not concepts
    qual = rel(onto, t, "rdf:type").filter(pl.col("dest") == iri(onto, "mesh:Qualifier")).select("src")
    qual = rel(onto, t, "mesh:treeNumber").join(qual, on="src", how="semi").select(tn="dest")
    return (pl.concat(parts).join(qual, left_on="child", right_on="tn", how="anti")
            .join(qual, left_on="parent", right_on="tn", how="anti"))


def records(onto, t):
    '''[iri, src]: a tree number's record is its descriptor, an SCR's is itself.'''
    return pl.concat([rel(onto, t, "mesh:treeNumber").select(iri="dest", src="src"),
                      rel(onto, t, "mesh:preferredMappedTo", "mesh:mappedTo").select(iri="src", src="src")]).unique()

import torch
import torch_geometric.transforms as T
import numpy as np
import pandas as pd

from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from collections import defaultdict, Counter

VIEWS = {}
def view(name):
    def register(fn):
        VIEWS[name] = fn
        return fn
    return register

@view("text")
def load_text(cfg):
    return torch.from_numpy(np.load("cache/entity_embeddings.npy")).float()

@view("graph")
def load_graph(cfg):
    ids = pd.read_csv("cache/entity_ids.csv", index_col=0)["entity"].tolist()
    row = {e: i for i, e in enumerate(ids)}
    triples = []
    for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
        for line in open(f"{cfg.kg_path}/{ttl}", encoding="utf-8"):
            p = line.split("\t")
            if len(p) == 4 and p[1] != "rdf:type" and p[0] in row and p[2] in row:
                triples.append((row[p[0]], p[1], row[p[2]]))
    df = pd.DataFrame(triples, columns=["s", "p", "o"]).drop_duplicates()

    data = HeteroData()
    data["entity"].num_nodes = len(ids)
    for p, g in df.groupby("p"):
        data["entity", p, "entity"].edge_index = torch.from_numpy(np.stack([g.s.values, g.o.values]))

    data = T.ToUndirected(merge=False)(data)
    return NeighborLoader(data, num_neighbors=list(cfg.graph.fanout), input_nodes=("entity", None), batch_size=cfg.graph.batch_size, shuffle=False, subgraph_type="directional")

def load_node_inputs(cfg):
    '''
    
    '''
    unknown = set(cfg.node.views) - set(VIEWS)
    if unknown:
        raise ValueError(f"Unknown views {sorted(unknown)}; known: {sorted(VIEWS)}")
    return {v: VIEWS[v](cfg) for v in cfg.node.views}

def load_class_labels(cfg, min_members=5):
    '''
    Returns a padded LongTensor with shape (N, 25), row-aligned with entity IDs.
    The padding value is the number of classes in the taxonomy, so the multihot target is a scatter with padding dropped

    Output:
        Y: The padded LongTensor
        vocab: The list of classes, filtered to only classes >= min_members
    '''

    # Read in entities as just [entity, index]
    ids = pd.read_csv("cache/entity_ids.csv", index_col=0)["entity"].tolist()
    row = {e: i for i, e in enumerate(ids)}

    # Stream the lines of each fact file into entity_classes, which maps [entity: [list_of_classes]]
    # TODO: Make this a generalizable selection from cfg instead of hardcoding YAGO
    # TODO: This should be distributable for large datasets (i.e. the full YAGO KG, >100GB), 
    #       handle that once first round of experiments are done - maybe have an upstream converter from ttl to make this easier?
    entity_classes = defaultdict(set)
    for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
        for line in open(f"{cfg.kg_path}/{ttl}", encoding="utf-8"):
            p = line.split("\t")
            if len(p) > 2 and p[1] == "rdf:type" and p[0] in row:
                entity_classes[p[0]].add(p[2].strip())

    # Count up the occurrences of each class in the graph, filter down to just those with >= min_members,
    # and create a padded tensor. col is used for indexing each class's representation within Y
    size = Counter(c for s in entity_classes.values() for c in s)
    vocab = sorted(c for c, n in size.items() if n >= min_members)
    col = {c: j for j, c in enumerate(vocab)}
    width = max(sum(c in col for c in cs) for cs in entity_classes.values())
    Y = torch.full((len(ids), width), len(vocab), dtype=torch.long)

    # For each entity that has at least one rdf:type, get the column indices of each type that comprises that entity,
    # and patch those indices in as the first elements of that entity's corresponding class row
    for entity, classes in entity_classes.items():
        col_indices = sorted(col[c] for c in classes if c in col)
        Y[row[entity], :len(col_indices)] = torch.tensor(col_indices, dtype=torch.long)
    return Y, vocab

def shuffle_classes(cfg, Y, class_vocab):
    '''
    Create a permuted entity-class tensor, where the class lists of entities with the same number of classes are shuffled
    Output:
        Y[perm]: The shuffled variant of the input entity-class tensor Y
    '''
    k = (Y < len(class_vocab)).sum(1)
    g = torch.Generator().manual_seed(cfg.seed)
    perm = torch.arange(len(Y))
    for c in k.unique():
        idx = (k == c).nonzero().squeeze(1)
        perm[idx] = idx[torch.randperm(len(idx), generator=g)]

    return Y[perm]
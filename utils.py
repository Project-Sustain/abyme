import torch
import numpy as np

VIEWS = {}
def view(name):
    def register(fn):
        VIEWS[name] = fn
        return fn
    return register

@view("text")
def load_text(cfg):
    return torch.from_numpy(np.load("cache/entity_embeddings.npy")).float()

def load_node_inputs(cfg):
    unknown = set(cfg.node.views) - set(VIEWS)
    if unknown:
        raise ValueError(f"Unknown views {sorted(unknown)}; known: {sorted(VIEWS)}")
    return {v: VIEWS[v](cfg) for v in cfg.node.views}

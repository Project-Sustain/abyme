# Read in embeddings from /cache (or elsewhere if specified)
# Use TensorBoard to produce visualizations of embeddings

import numpy as np
import pandas as pd
from cuml.manifold import UMAP

def load(path):
    X = np.load(path).astype(np.float32)            # cuML needs float32
    X /= np.linalg.norm(X, axis=1, keepdims=True)   # on unit vectors, euclidean ranks neighbours exactly like cosine
    return X

def add_coords(run, e2d, q2d, path="cache/table.parquet"):
    t = pd.read_parquet(path)
    xy = np.empty((len(t), 2), np.float32)
    for kind, arr in (("entity", e2d), ("query", q2d)):
        m = (t["kind"] == kind).to_numpy()
        xy[m] = arr[t.loc[m, "vec_row"].to_numpy()]   # look up by vec_row, so the table's row order doesn't matter
    t[f"{run}_x"], t[f"{run}_y"] = xy[:, 0], xy[:, 1]
    t.to_parquet(path, index=False)

E = load("cache/entity_embeddings.npy")   # 520k x 1024, about 2.1 GB on the GPU
Q = load("cache/query_embeddings.npy")

reducer = UMAP(n_neighbors=15, n_components=2, metric="euclidean", random_state=0)
e2d = reducer.fit_transform(E)            # map fitted on all entities
q2d = reducer.transform(Q)                # queries placed onto that map



np.save("cache/entity_umap2d.npy", e2d)
np.save("cache/query_umap2d.npy", q2d)
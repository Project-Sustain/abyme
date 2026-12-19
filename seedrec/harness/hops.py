import os
import numpy as np
from numba import njit, prange
from scipy.sparse import coo_matrix

KG = "../data/version_4.5/data"
GRAPH_CACHE = "cache/graph.npz"


def load_graph(entities):
    '''Graph is traversed bidirectionally'''
    n = len(entities)
    if os.path.exists(GRAPH_CACHE):
        g = np.load(GRAPH_CACHE)
        if int(g["n"]) == n:
            return g["indptr"], g["indices"]
    row = {e: i for i, e in enumerate(entities)}
    src, dst = [], []
    for ttl in ("yago-facts.ttl", "yago-beyond-wikipedia.ttl"):
        with open(f"{KG}/{ttl}", encoding="utf-8") as f:
            for line in f:
                parts = line.split("\t")
                if len(parts) > 3 and parts[1] != "rdf:type" and parts[0] in row and parts[2] in row:
                    src.append(row[parts[0]]); dst.append(row[parts[2]])
    s, d = np.array(src), np.array(dst)
    keep = s != d
    s, d = s[keep], d[keep]
    a = coo_matrix((np.ones(2 * len(s), np.int8), (np.r_[s, d], np.r_[d, s])), shape=(n, n)).tocsr()
    a.sum_duplicates()
    indptr, indices = a.indptr.astype(np.int64), a.indices.astype(np.int32)
    tmp = GRAPH_CACHE + ".tmp.npz"
    np.savez(tmp, n=n, indptr=indptr, indices=indices)
    os.replace(tmp, GRAPH_CACHE)
    return indptr, indices


@njit
def _bfs(indptr, indices, golds, seeds, cap, hub_degree):
    dist = np.full(len(indptr) - 1, -1, np.int8)
    queue = np.empty(len(indptr) - 1, np.int32)
    tail = 0
    for g in golds:
        if dist[g] < 0:
            dist[g] = 0; queue[tail] = g; tail += 1
    left = 0
    for s in seeds:
        left += dist[s] < 0
    head = 0
    while head < tail and left > 0:
        u = queue[head]; head += 1
        if dist[u] >= cap - 1:      # a node at cap - 1 only reaches nodes at cap, which is the fallback value
            break
        # hubs can be reached but not passed through; a gold source is always expanded
        if hub_degree > 0 and dist[u] > 0 and indptr[u + 1] - indptr[u] > hub_degree:
            continue
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue[tail] = v; tail += 1
                for s in seeds:
                    left -= s == v
    out = np.empty(len(seeds), np.int8)
    for i in range(len(seeds)):
        d = dist[seeds[i]]
        out[i] = cap if d < 0 else d
    return out


@njit(parallel=True)
def nearest_gold_hops(indptr, indices, gold_rows, gold_ptr, seed_rows, seed_ptr, cap=4, hub_degree=0):
    """Hops from each seed to its question's nearest gold.
    cap: The upper bound for counting hops. Any distance > cap will be rounded down.
    | Question | Gold_Rows | Seed_Rows |
    Question q owns gold_rows[gold_ptr[q]:gold_ptr[q+1]] and seed_rows[seed_ptr[q]:seed_ptr[q+1]]."""
    out = np.empty(len(seed_rows), np.int8)
    for q in prange(len(gold_ptr) - 1):
        a, b = seed_ptr[q], seed_ptr[q + 1]
        if b > a:
            out[a:b] = _bfs(indptr, indices, gold_rows[gold_ptr[q]:gold_ptr[q + 1]], seed_rows[a:b], cap, hub_degree)
    return out

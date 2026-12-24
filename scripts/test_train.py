'''Plain asserts for evaluate() in scripts/train.py. Run from abyme/: env -u PYTHONPATH $ROOT/envs/abyme/bin/python -B -m scripts.test_train'''
import math

import torch
from box_embeddings.parameterizations.sigmoid_box_tensor import SigmoidBoxTensor

import scripts.train as T
from models.concept_boxes import ConceptBoxes

# 1 -> 0, 2 -> 0, 3 -> 1, 4 -> 1, 5 -> 2, 6 -> 2, 7 -> {4, 5}
E = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 7],
                  [0, 0, 1, 1, 2, 2, 4, 5]])
P = dict(no_cuda=True, vol_temp=0.1, intersect_temp=0.01, beta=-1.0, sib_draws=4,
         loss_weights=dict(nest=1.0, disj=1.0, depth=0.01))
# Hand-placed 1-D boxes, ignoring the hierarchy where a case needs it: 6 wraps 3 more tightly than 3's parent 1,
# and 5 sticks out of its parent 2
BOX = [(0.01, 0.99), (0.05, 0.45), (0.55, 0.95), (0.10, 0.20), (0.30, 0.40), (0.50, 0.70), (0.08, 0.25), (0.32, 0.38)]
m = ConceptBoxes(P, E, len(BOX), d=1)
z, Z = torch.tensor(BOX).T[:, :, None]
with torch.no_grad():
    m.boxes.weight.copy_(SigmoidBoxTensor.W(z, Z).reshape(len(BOX), 2))

# 3: containers 6 (vol .17), parent 1 (.40), root 0 (.98) all score 0 and rank by volume, so its ancestors rank
#    2 and 3 (AP 7/12) and the parent loses only to 6, a non-ancestor (filtered rank 2). Breaking the tie toward
#    the larger box would give AP 1 and rank 1.
# 5: 0 contains it, 2 only overlaps it: ancestors rank 1, 2 (AP 1); filtering drops 0, so its parent ranks 1.
# 7: containers 4, 1, 0 rank 1-3; the disjoint boxes tie and rank by volume: 3 (.10), 6 (.17), 5 (.20), 2 (.40).
#    Ancestors rank 1, 2, 3, 6, 7 (AP 92/105); parent 4 ranks 1, parent 5 ranks 6 - 3 = 3; the best counts.
ap = {3: 7 / 12, 5: 1.0, 7: 92 / 105}
want = {"eval/map": sum(ap.values()) / 3, "eval/mrr": (0.5 + 1 + 1) / 3, "eval/hits@1": 2 / 3, "eval/hits@2": 1.0,
        "eval/map_leaf": (ap[3] + ap[7]) / 2, "eval/mrr_leaf": 0.75, "eval/hits@1_leaf": 0.5, "eval/hits@2_leaf": 1.0,
        "eval/map_inner": 1.0, "eval/mrr_inner": 1.0, "eval/hits@1_inner": 1.0, "eval/hits@2_inner": 1.0}
ids = torch.tensor([3, 5, 7])


def check(got):
    assert got.keys() == want.keys(), got.keys()
    assert all(math.isclose(got[k], want[k], rel_tol=1e-6) for k in want), got


check(T.evaluate(m, ids, [1, 2], eps=1e-6))
T.CHUNK, T.QUERIES = 1, 2  # one candidate per chunk, and a second query batch
check(T.evaluate(m, ids, [1, 2], eps=1e-6))

# s is 0 for a container, log of the covered fraction for a partial overlap, log(eps / width) when disjoint
b = torch.tensor(BOX)
s = T.scores(b[:, :1], b[:, 1:], torch.tensor([5]), 1e-6)
assert s[0, 0] == 0 and math.isclose(s[0, 2], math.log(0.75), rel_tol=1e-5)
assert math.isclose(s[0, 1], math.log(1e-6 / 0.2), rel_tol=1e-5)

print("ok")

# PyTorch and PyG refresher

Study material for writing the seedrec model and training code. It is not an implementation. Every snippet uses toy shapes (8 queries, 100 nodes, d=16) and is generic on purpose.

Environment notes:

- `envs/seedrec` has torch 2.13.0+cu129 and Hydra 1.3.7. PyG (`torch_geometric`) is **not installed** there. Install instructions are in section 9.
- Every PyTorch snippet below was run on CPU in `envs/seedrec`. The PyTorch snippets build on each other: imports and the `ResMLP` class are defined once (sections 1 and 3) and reused later.
- PyG snippets were run in `envs/gfmrag` (torch 2.8.0+cu128, torch_geometric 2.8.0.post1), except the `NeighborLoader` ones. See section 11 for why.
- Scratch scripts that produced the outputs shown here are in `agents/scratch/pyg-refresher/`.

Contents: PyTorch (1 Tensors, 2 Autograd, 3 Modules, 4 Training loop, 5 Retrieval losses, 6 Data, 7 Practicalities, 8 Sanity checks). PyG (9 Data and HeteroData, 10 Message passing, 11 Scaling, 12 GNN encoder plus retrieval loss). Then further reading.

---

# Part 1: PyTorch

## 1. Tensors

A tensor has a shape, a dtype and a device. Most bugs are one of those three not matching what you thought. `torch.from_numpy` shares memory with the array and keeps its dtype, so a float16 `.npy` gives a float16 tensor. `np.load(..., mmap_mode="r")` returns a lazy, read-only view of the file. Fancy-indexing it (`mm[[3, 7, 42]]`) reads only those rows into a normal in-RAM array. Basic slicing (`mm[10:20]`) stays a read-only view, and `torch.from_numpy` on it warns about non-writable memory.

```python
# run: torch
import os, tempfile, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

x_np = np.random.default_rng(0).standard_normal((100, 16)).astype(np.float16)
path = os.path.join(tempfile.mkdtemp(), "nodes.npy")
np.save(path, x_np)

mm = np.load(path, mmap_mode="r")            # lazy, read-only
rows = torch.from_numpy(mm[[3, 7, 42]])      # copy of 3 rows, writable
print(rows.dtype, rows.shape, rows.device)

lin = nn.Linear(16, 16)                      # fp32 weights
try:
    lin(rows)                                # fp16 input, fp32 weights
except RuntimeError as e:
    print("error:", e)
print(lin(rows.float()).dtype)               # fix 1: cast the input
with torch.autocast("cpu", dtype=torch.bfloat16):
    print(lin(rows).dtype)                   # fix 2: autocast casts for you
```

Output:

```
torch.float16 torch.Size([3, 16]) cpu
error: mat1 and mat2 must have the same dtype, but got Half and Float
torch.float32
torch.bfloat16
```

Indexing, `@`, `topk`, `gather`, broadcasting:

```python
# run: torch
q = F.normalize(torch.randn(8, 16), dim=-1)       # 8 queries, unit length
nodes = F.normalize(torch.randn(100, 16), dim=-1) # 100 nodes
scores = q @ nodes.T                              # (8, 100)
vals, ids = scores.topk(5, dim=1)                 # both (8, 5), sorted descending
gold = torch.randint(0, 100, (8, 2))              # 2 gold node ids per query

print(nodes[gold].shape)                          # index tensor adds dims: (8, 2, 16)
gold_scores = scores.gather(1, gold)              # (8, 2): score of each gold
same = scores[torch.arange(8)[:, None], gold]     # same thing with advanced indexing
print(gold_scores.shape, torch.equal(gold_scores, same))
rank = (scores[:, None, :] > gold_scores[..., None]).sum(-1)   # (8, 2): 0 = top-1
print(rank.shape)

a, b = torch.randn(8), torch.randn(8, 1)
print((a - b).shape)                              # (8, 8), not (8,): silent broadcast
```

Output:

```
torch.Size([8, 2, 16])
torch.Size([8, 2]) True
torch.Size([8, 2])
torch.Size([8, 8])
```

Gotchas:

- Mixed dtypes in a matmul or Linear raise an error. Mixed dtypes in element-wise ops silently promote, which can double memory.
- Shapes `(8,)` and `(8, 1)` broadcast to `(8, 8)`. Print shapes whenever you subtract, compare or multiply two things that came from different places. `keepdim=True` on reductions helps.
- `topk` returns `(values, indices)`. Indices refer to positions in the tensor you ran it on. If you ran it on a candidate subset, map back with `cand_ids[ids]`.

## 2. Autograd

Any tensor with `requires_grad=True` records the operations applied to it. `loss.backward()` walks the recorded graph and **adds** into each leaf's `.grad`. Hence `zero_grad` each step. `.detach()` returns a tensor that shares memory but has no graph. `torch.no_grad()` turns off recording. `torch.inference_mode()` does the same and is a bit faster, but tensors created inside it can never be used in autograd later.

```python
# run: torch
w = torch.tensor([1.0, 2.0], requires_grad=True)
(w ** 2).sum().backward()
print(w.grad)                       # d/dw of sum(w^2) = 2w
(w ** 2).sum().backward()
print(w.grad)                       # accumulated: 4w
w.grad = None                       # what optimizer.zero_grad(set_to_none=True) does

y = w.detach()                      # same memory, no graph
print(y.requires_grad, y.data_ptr() == w.data_ptr())
with torch.no_grad():
    print((w * 2).requires_grad)
with torch.inference_mode():
    z = w * 2
    print(z.requires_grad, z.is_inference())
try:
    (z * w).sum().backward()
except RuntimeError as e:
    print("error:", str(e)[:70])
```

Output:

```
tensor([2., 4.])
tensor([4., 8.])
False True
False
False True
error: Inference tensors cannot be saved for backward. Please do not use Tens
```

Gotchas:

- Use `no_grad` or `inference_mode` for evaluation and for computing anything you will only use as a constant (for example, a negative-sampling pool). Use `no_grad` if the result might feed a later training step.
- Integer tensors cannot require grad. Index tensors never carry gradient. Gradient flows through the *values* gathered by an index, not through the index.

## 3. nn.Module

A module owns parameters and defines `forward`. Assigning an `nn.Module` or `nn.Parameter` as an attribute in `__init__` registers it. Plain tensors and Python lists of modules do not register (use `nn.ModuleList`). `state_dict()` is an ordered name-to-tensor mapping of parameters and buffers. `train()` and `eval()` flip a flag that changes dropout and batch-norm behaviour; they do not touch gradients.

The residual with a zero-initialised last layer, `z = x + g(x)`:

```python
# run: torch
class ResMLP(nn.Module):
    def __init__(self, d, h, p=0.0):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, d))
        nn.init.zeros_(self.g[-1].weight)
        nn.init.zeros_(self.g[-1].bias)

    def forward(self, x):
        return x + self.g(x)

torch.manual_seed(0)
m = ResMLP(16, 32, p=0.5)
x = F.normalize(torch.randn(8, 16), dim=-1)
print("step-0 output == input:", torch.equal(m(x), x))

loss = (m(x) - torch.randn(8, 16)).pow(2).mean()
loss.backward()
for name, p in m.named_parameters():
    print(f"{name:12s} grad norm {p.grad.norm().item():.4f}")
print(list(m.state_dict().keys()))

nn.init.normal_(m.g[-1].weight, std=0.1)          # break the zero init, otherwise dropout has no visible effect
m.train(); print("train, same input twice equal:", torch.equal(m(x), m(x)))  # dropout is random
m.eval();  print("eval,  same input twice equal:", torch.equal(m(x), m(x)))
nn.init.zeros_(m.g[-1].weight)
```

Output:

```
step-0 output == input: True
g.0.weight   grad norm 0.0000
g.0.bias     grad norm 0.0000
g.3.weight   grad norm 0.1726
g.3.bias     grad norm 0.2144
['g.0.weight', 'g.0.bias', 'g.3.weight', 'g.3.bias']
train, same input twice equal: False
eval,  same input twice equal: True
```

Why zero weight plus zero bias still trains. For the last layer `y = W h + b` with `W = 0`, the gradient of the loss w.r.t. `W` is `dL/dy · hᵀ`, and w.r.t. `b` is `dL/dy`. Neither involves `W`. `h` (the hidden activation) is non-zero because the first layer is randomly initialised, and `dL/dy` is non-zero because the output `x + 0` is not the target. So the last layer gets a real gradient at step 1. The *first* layer gets exactly zero gradient at step 1, because `dL/dh = Wᵀ · dL/dy = 0`. That is expected, as the printout shows. After the first optimiser step `W` is non-zero and the whole network trains. The thing that does break is zero-initialising *every* layer: then `h` is zero too and nothing gets a gradient except the final bias.

Gotchas:

- `x + g(x)` needs `g` to output the same last dimension as its input. A different width needs a projection on the skip path.
- Zero init is only exact at step 0 with a Linear last layer. Do not add a final normalisation or activation after the residual if you want step 0 to equal the baseline bit for bit.
- Forgetting `model.eval()` at evaluation time leaves dropout on. With `p=0` (no dropout, no batch norm) it makes no difference, but set it anyway.
- Saving parameters: `m.state_dict()` copies references, not values. `copy.deepcopy(m.state_dict())` if you want a snapshot.

## 4. The training loop

Per step: zero the gradients, forward, loss, `backward`, clip, `optimizer.step()`, then `scheduler.step()`. Order matters: the scheduler goes after the optimiser. `AdamW` decouples weight decay from the gradient. Do not decay biases (and, in other models, norm parameters) if you care; a common split is two parameter groups.

```python
# run: torch
torch.manual_seed(0)
X = F.normalize(torch.randn(256, 16), dim=-1)
Y = X + 0.3 * torch.tanh(X @ torch.randn(16, 16))       # a target the residual can learn

model = ResMLP(16, 64)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
steps, warmup = 200, 20
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * s / steps)))

for step in range(steps):
    idx = torch.randint(0, 256, (64,))
    loss = F.mse_loss(model(X[idx]), Y[idx])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # pre-clip norm
    opt.step()
    sched.step()
    if step in (0, 1, 50, 199):
        print(step, f"loss {loss.item():.4f}  grad-norm {gnorm.item():.3f}  lr {sched.get_last_lr()[0]:.5f}")
```

Output:

```
0 loss 0.0339  grad-norm 0.028  lr 0.00030
1 loss 0.0360  grad-norm 0.023  lr 0.00045
50 loss 0.0049  grad-norm 0.011  lr 0.00254
199 loss 0.0020  grad-norm 0.004  lr 0.00000
```

Gotchas:

- `clip_grad_norm_` rescales so the global norm is at most `max_norm`, and *returns the norm before clipping*. Log it. A norm that is always far above `max_norm` means you are clipping every step and effectively using a different learning rate.
- `LambdaLR` multiplies the base LR by what your lambda returns. The lambda receives the step count, starting at 0.
- Common built-ins: `CosineAnnealingLR`, `OneCycleLR`, `LinearLR`, chained with `SequentialLR`.
- If you add parameters after creating the optimiser (for example, a learnable temperature), they are not optimised unless you pass them in.

## 5. Losses for retrieval

Score = inner product. For `B` queries and `C` candidate nodes, `logits = q @ cand.T / tau` has shape `(B, C)`. Softmax over each row gives a distribution over candidates. Cross entropy (InfoNCE) pushes the gold's probability up relative to every other candidate in the set.

**In-batch negatives, one gold per query.** Take one gold per query. The candidates are the batch's golds. Query `i`'s positive is column `i`, everything else is a negative:

```python
# run: torch
B, N, d, tau = 8, 100, 16, 0.05
nodes = F.normalize(torch.randn(N, d), dim=-1)
q = F.normalize(torch.randn(B, d), dim=-1)
gold = torch.randint(0, N, (B, 2))                      # 2 golds per query

pos = nodes[gold[:, 0]]                                 # first gold of each query, (B, d)
logits = q @ pos.T / tau                                # (B, B)
loss_inbatch = F.cross_entropy(logits, torch.arange(B))
print("in-batch CE:", loss_inbatch.item())
```

False negatives: if another query in the batch has the same gold (or any gold of yours), its column counts as a negative for you. The mask version below fixes that.

**Several golds per query.** Build one candidate set: the golds of the batch, plus sampled negatives, de-duplicated. Mark which candidates are gold for which query with a boolean mask. A candidate that is gold for query `i` is positive for `i` no matter how it got into the set. A mask also removes the false-negative problem.

```python
# run: torch
neg = torch.randint(0, N, (32,))                        # sampled negatives (uniform here)
cand = torch.unique(torch.cat([gold.flatten(), neg]))   # (C,) node ids
logits = q @ nodes[cand].T / tau                        # (B, C)
pos_mask = (cand[None, :, None] == gold[:, None, :]).any(-1)   # (B, C) bool
print(logits.shape, pos_mask.sum(1))                    # >= 1 positive per row

logp = logits.log_softmax(dim=1)

# A) log-sum-exp over positives: -log( sum_{p in gold} softmax_p )
loss_lse = -(logits.masked_fill(~pos_mask, float("-inf")).logsumexp(1) - logits.logsumexp(1)).mean()

# B) average of per-positive CE: -(1/|gold|) sum_{p in gold} log softmax_p
loss_avg = (-(logp * pos_mask).sum(1) / pos_mask.sum(1)).mean()

# B) is cross entropy with a soft target that is uniform over the golds
target = pos_mask.float() / pos_mask.sum(1, keepdim=True)
loss_soft = F.cross_entropy(logits, target)
print(loss_lse.item(), loss_avg.item(), loss_soft.item())
print("avg == soft:", torch.allclose(loss_avg, loss_soft))

# with exactly one positive per row, A, B and plain CE coincide
one = F.one_hot(torch.arange(B), B).bool()
l = torch.randn(B, B)
a = -(l.masked_fill(~one, float("-inf")).logsumexp(1) - l.logsumexp(1)).mean()
print("K=1:", torch.allclose(a, F.cross_entropy(l, torch.arange(B))))
```

Output of the three snippets in order:

```
in-batch CE: 5.765501499176025
torch.Size([8, 41]) tensor([2, 2, 2, 2, 2, 2, 2, 2])
5.662190914154053 8.519353866577148 8.519353866577148
avg == soft: True
K=1: True
```

What each does:

- **A, log-sum-exp over positives**: only the *total* probability mass on the gold set matters. The model may put all of it on one gold and ignore the rest. It does not need to rank every gold high. Matches "any gold in the top k" style metrics.
- **B, per-positive average (soft uniform target)**: every gold is pulled toward the same probability `1/|gold|`. Pushes all golds up, so it ranks the whole gold set better, but with many golds it competes with itself, and the loss can never reach 0. The minimum is `ln |gold|`.
- Use the metric you will report to decide. If recall@k over all golds is the metric, B (or a mix) is the natural choice. If hit@k is the metric, A.
- Queries with different numbers of golds weigh equally in the means above. Sum over positives instead of averaging if you want golds to weigh equally.

**Temperature.** Unit-length vectors give cosines in `[-1, 1]`, so with `tau = 1` the softmax is almost uniform and the loss stays near `ln C`. Dividing by `tau` around 0.02-0.1 sharpens it. Either fix `tau` (treat it as a hyperparameter) or learn it as `log_scale = nn.Parameter(torch.tensor(np.log(1/0.05)))` and use `logits = q @ k.T * log_scale.exp()`, clamping the scale (e.g. max 100) to avoid blow-up.

**Normalise or not.**

- Normalised (cosine): logits are bounded, so you need a temperature. The norm cannot be used as a popularity or prior signal. Stable training. The frozen baseline vectors are already unit length, so the baseline is exactly cosine.
- Un-normalised (raw dot product): the model can express a per-node bias through the norm, which can help if some nodes are gold far more often than others. It also lets high-norm nodes win every query (hubness) and logits can grow without bound.
- With the residual `z = x + g(x)`, `z` leaves the unit sphere as soon as `g` is non-zero. Choose explicitly: re-normalise `z` (`F.normalize(z, dim=-1)`) or leave the norm free. If you re-normalise, step 0 is still exact, because `x` is already unit length (up to fp16 rounding).
- Whatever you pick for training, rank with the same scoring at test time.

Gotchas:

- Sampling bias depends on how negatives are drawn. Uniform negatives give every node the same sampling probability, which adds the same constant to every logit and cancels in the softmax. In-batch negatives are other queries' golds, so a node is drawn as a negative in proportion to how often it is gold, and popular nodes get pushed down harder than a full softmax would push them. The standard fix is the logQ correction: during training only, subtract `log p_j` (node `j`'s sampling probability, e.g. its share of training gold slots) from its logit (Yi et al., RecSys 2019, "Sampling-bias-corrected neural modeling"). With a mixed candidate set, `p_j` is the mixed probability.
- `F.cross_entropy` takes raw logits, not probabilities. It applies `log_softmax` itself. It accepts class indices or, since torch 1.10, probability targets of the same shape as the logits.
- Gradients flow into both `q` and the candidate vectors. If the candidate vectors are precomputed constants, build them under `no_grad`/as a plain tensor with `requires_grad=False`; the gradient then only reaches whatever transforms `q`.

## 6. Data

Datasets define `__len__` and `__getitem__`. `DataLoader` batches indices, calls `__getitem__` for each, and merges results with `collate_fn`. The default collate stacks tensors and fails if shapes differ. Gold lists have variable length, so write a collate that pads them with `-1` and returns a mask.

```python
# run: torch
from torch.utils.data import Dataset, DataLoader

class QDataset(Dataset):
    def __init__(self, golds):                      # list of lists of node ids
        self.golds = golds
    def __len__(self):
        return len(self.golds)
    def __getitem__(self, i):
        return i, torch.tensor(self.golds[i])       # query row, variable-length golds

def collate(batch):
    qi = torch.tensor([b[0] for b in batch])
    golds = torch.nn.utils.rnn.pad_sequence([b[1] for b in batch], batch_first=True, padding_value=-1)
    return qi, golds, golds >= 0                    # (B,), (B, Kmax), (B, Kmax) valid mask

golds = [[1, 2], [3], [4, 5, 6], [7], [8, 9], [10], [11, 12, 13, 14], [15]]
dl = DataLoader(QDataset(golds), batch_size=4, shuffle=True, collate_fn=collate)
qi, g, valid = next(iter(dl))
print(qi, g.shape, valid.sum(1))

# No DataLoader needed when everything is already a tensor (on the GPU in real use):
Q = torch.randn(8, 16)
G = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in golds], batch_first=True, padding_value=-1)
perm = torch.randperm(len(Q))
for s in range(0, len(Q), 4):
    b = perm[s:s + 4]
    qb, gb = Q[b], G[b]
    print(qb.shape, gb.shape)
```

Output:

```
tensor([5, 7, 0, 2]) torch.Size([4, 3]) tensor([1, 1, 2, 3])
torch.Size([4, 16]) torch.Size([4, 4])
torch.Size([4, 16]) torch.Size([4, 4])
```

The second loop is usually the right choice here. Queries, golds and embeddings all fit on one GPU (see section 7 for sizes). Indexing a GPU tensor with a permutation slice has no worker processes, no pickling and no host-to-device copies. Create the permutation on the same device (`torch.randperm(n, device=dev)`). Use a `DataLoader` when `__getitem__` does real work (reading files, tokenising, sampling from disk) or when data is too big for the GPU.

Gotchas:

- Padding id `-1` is a bad index. `nodes[-1]` silently returns the last node. Always `masked_fill` or clamp before indexing, then apply the mask.
- `shuffle=True` reshuffles each epoch with the global RNG. For reproducibility pass `generator=torch.Generator().manual_seed(0)`.
- `num_workers > 0` re-imports or forks the process. Start with 0 and measure.
- Last partial batch: a batch of size 1 or 2 makes in-batch negatives meaningless. `drop_last=True` (or skip the tail in the manual loop).

## 7. Practicalities

**Device placement.** Move the model with `model.to(device)` (in place for modules) and tensors with `t = t.to(device)` (not in place for tensors). Everything in one op must be on the same device. Build a tensor on the right device directly (`torch.randn(3, device=dev)`) rather than creating it on CPU and copying.

**Seeding.** Seed Python, NumPy and torch. Bit-exact reproducibility on GPU is not guaranteed: atomics-based ops (scatter-add, `index_add_`, and therefore most GNN aggregation) are non-deterministic. `torch.use_deterministic_algorithms(True)` makes ops raise an error when they have no deterministic implementation (the reproducibility notes' example is CUDA `index_add_`). Deterministic cuBLAS matmuls also need `CUBLAS_WORKSPACE_CONFIG=:4096:8` set in the environment; the error message names the variable if it is missing. It is slower. Use it to debug a mysterious difference, not by default. Expect run-to-run differences of the size of seed noise on GPU anyway; compare means over seeds.

**Memory.** A 521,438 × 1024 matrix is 534,000,000 values: about 1.07 GB in fp16, 2.14 GB in fp32. That fits on an 80 GB A100 many times over. The expensive objects are the *activations*, not the table: logits `(B, C)` in fp32 for `B = 1024`, `C = 20000` is 82 MB, and a full `(B, 521k)` matrix is 2.1 GB per 1024 queries, plus the same again for the gradient and the softmax.

**Mixed precision.** On an A100 use bf16 autocast: same exponent range as fp32, so no `GradScaler` is needed. fp16 autocast needs `torch.amp.GradScaler`. Autocast runs matmuls and Linear layers in low precision and keeps reductions and the softmax/cross-entropy in fp32. Weights stay fp32. Compute the loss from `logits.float()` anyway if you are unsure. Autocast also solves the fp16 input vs fp32 weight mismatch from section 1.

**Checkpointing.** Save a dict: `model.state_dict()`, `optimizer.state_dict()`, scheduler state, step, and the config as plain data. Do not pickle the whole module: it breaks when the class moves or is renamed. To load, rebuild the module from the saved config, then `load_state_dict`.

```python
# run: torch
import io
from omegaconf import OmegaConf
from hydra.utils import instantiate

cfg = OmegaConf.create({"model": {"_target_": "torch.nn.Linear", "in_features": 16, "out_features": 4}})
model = instantiate(cfg.model)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
buf = io.BytesIO()                                        # a file path in real use
torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": 123,
            "cfg": OmegaConf.to_container(cfg)}, buf)     # plain dict, not an OmegaConf object

buf.seek(0)
ckpt = torch.load(buf, map_location="cpu", weights_only=True)
model2 = instantiate(OmegaConf.create(ckpt["cfg"]).model)    # rebuild from config
model2.load_state_dict(ckpt["model"])
opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
opt2.load_state_dict(ckpt["opt"])
print(ckpt["step"], torch.equal(model.weight, model2.weight))

def seed_all(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)   # torch.manual_seed also seeds CUDA
seed_all(0)
print("fp16 GB:", 521_438 * 1024 * 2 / 1e9, " fp32 GB:", 521_438 * 1024 * 4 / 1e9)
```

Output:

```
123 True
fp16 GB: 1.067905024  fp32 GB: 2.135810048
```

Common bugs:

- Forgot `model.eval()` at evaluation, or forgot `model.train()` after evaluating. Wrap evaluation in a function that sets both.
- Forgot `zero_grad`: gradients accumulate, loss behaves strangely after step 1.
- In-place ops on tensors autograd needs. The error shows up at `backward`, not where the op is:

```python
# run: torch
x = torch.randn(3, requires_grad=True)
y = x.exp()
y.add_(1)                      # in-place on exp()'s output, which backward needs
try:
    y.sum().backward()
except RuntimeError as e:
    print("error:", str(e)[:90])
```

```
error: one of the variables needed for gradient computation has been modified by an inplace opera
```

- `.item()` or `float(loss)` every step forces a GPU sync. Accumulate `total += loss.detach()` and read once per log interval.
- Shape broadcasting that silently does the wrong thing (section 1). Assert shapes at function boundaries during development.
- Evaluating with `float16` vectors and `float32` weights without noticing: results differ slightly from training. Pick one path and use it in both.
- `torch.load` has `weights_only=True` by default (since torch 2.6, so also in 2.13). A checkpoint with arbitrary Python objects (the config as an OmegaConf object, for instance) will not load. Store plain dicts.

## 8. Sanity checks

Run these before any real experiment. All are a few lines.

1. **Loss at init.** Uniform logits give `ln(C)`. A freshly initialised model with temperature 1 on random unit vectors is close to it. A trained-baseline start (frozen embeddings) will be *below* `ln(C)`; compare it to the baseline loss computed by an independent code path.
2. **No missing gradients.** After one backward, every trainable parameter should have `.grad is not None`. With a zero-initialised last layer, the first layer's gradient is exactly zero at step 1 (section 3). That is expected. It must be non-zero from step 2.
3. **Overfit a tiny batch.** Fix 8 queries, train on only them for a few hundred steps. Loss should go to near its floor (0 for one gold, `ln|gold|` for the average-over-golds loss). If it cannot, the bug is in the model, loss, or data, and no amount of data will fix it.
4. **Step 0 equals baseline.** With a zero-initialised residual, `model(x)` must be bit-identical to `x`, and metrics computed through the model must equal the metrics of the frozen baseline. This single check validates the data indexing, evaluation code and the init.

```python
# run: torch
B, N, d, tau = 8, 100, 16, 0.05
nodes = F.normalize(torch.randn(N, d), dim=-1)
q = F.normalize(torch.randn(B, d), dim=-1)
gold = torch.randint(0, N, (B, 2))
pos_mask = F.one_hot(gold, N).sum(1).bool()             # (B, N): all N nodes as candidates

def lse_loss(logits, pos_mask):
    return -(logits.masked_fill(~pos_mask, float("-inf")).logsumexp(1) - logits.logsumexp(1)).mean()

# 1) loss at init
expected = torch.log(N / pos_mask.sum(1).float()).mean().item()      # ln(N/K_i) averaged; K_i = #distinct golds
print("ln N:", np.log(N), " uniform logits:", lse_loss(torch.zeros(B, N), pos_mask).item(), " ln(N/K):", expected)
print("one gold, uniform:", F.cross_entropy(torch.zeros(B, N), gold[:, 0]).item())

# 4) step 0 == baseline
model = ResMLP(d, 64)
print("step 0 == baseline:", torch.equal(model(q), q))

# 2) grads flow (after one step both get checked)
opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
def step():
    loss = lse_loss(model(q) @ nodes.T / tau, pos_mask)
    opt.zero_grad(); loss.backward()
    return loss.item(), {n: p.grad.abs().sum().item() for n, p in model.named_parameters()}
l0, g0 = step(); opt.step()
print("step 1 grads:", {k: round(v, 4) for k, v in g0.items()})
l1, g1 = step(); opt.step()
print("step 2 grads:", {k: round(v, 4) for k, v in g1.items()})

# 3) overfit the tiny batch
for _ in range(300):
    l, _ = step(); opt.step()
print(f"loss {l0:.3f} -> {l:.4f}")
with torch.no_grad():
    top1 = (model(q) @ nodes.T).argmax(1)
print("top-1 is a gold for", pos_mask[torch.arange(B), top1].sum().item(), "of", B, "queries")
```

Output:

```
ln N: 4.605170185988092  uniform logits: 3.998666763305664  ln(N/K): 3.998666763305664
one gold, uniform: 4.605170726776123
step 0 == baseline: True
step 1 grads: {'g.0.weight': 0.0, 'g.0.bias': 0.0, 'g.3.weight': 161.021, 'g.3.bias': 33.2773}
step 2 grads: {'g.0.weight': 13.7747, 'g.0.bias': 6.4512, 'g.3.weight': 154.2652, 'g.3.bias': 31.0438}
loss 11.786 -> 0.0000
top-1 is a gold for 8 of 8 queries
```

Gotchas:

- With `K` golds sharing the mass, the log-sum-exp loss floor is 0, but the uniform-logit start is `ln(N/K)`, not `ln N`.
- Overfitting a batch with a model that applies dropout needs `p=0` or `eval()` while checking.

---

# Part 2: PyTorch Geometric

PyG is **not installed in `envs/seedrec`**. PyG (2.8) needs only torch; the optional compiled extensions are not required for most layers but **`NeighborLoader` needs either `pyg-lib` or `torch-sparse`** (section 11). Commands from the official install page (https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html), to run yourself:

```bash
pip install torch_geometric
# optional extensions; ${TORCH} and ${CUDA} must match your torch build:
pip install pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html
```

For envs/seedrec that would be `torch-2.13.0+cu129`. Do not assume it exists. On the day this was written (checked by listing https://data.pyg.org/whl/): the index has pages for torch 2.13.0 with `cpu`, `cu126`, `cu130`, `cu132`, and **no `cu129` page** (the URL returns 404). The 2.13.0 pages I opened listed `pyg_lib` wheels only, no `torch_scatter`/`torch_sparse` (they were still present for torch 2.11). Check yourself before installing:

```bash
curl -s https://data.pyg.org/whl/ | grep -o 'torch-2\.13[^"<]*html'     # which pages exist
curl -s -o /dev/null -w "%{http_code}\n" "https://data.pyg.org/whl/torch-2.13.0%2Bcu129.html"
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Options if there is no matching wheel: the install page documents building from source (`pip install --verbose git+https://github.com/pyg-team/pyg-lib.git`), or using a torch build whose CUDA version has wheels. Whether to change the torch build for the env is your call. After installing, `import torch_geometric.typing as t; print(t.WITH_PYG_LIB, t.WITH_TORCH_SPARSE)` tells you what PyG found.

## 9. Data and HeteroData

A graph is `edge_index`, a `(2, E)` **long** tensor. Row 0 is the source, row 1 is the target; messages flow source to target by default. `Data` holds one graph: `x` is `(N, d)` node features and any other tensor with first dim `E` is edge-level (`edge_type`, `edge_attr`), with first dim `N` node-level. `HeteroData` holds one store per node type (`data['person'].x`) and one per edge type, keyed by a `(src_type, relation, dst_type)` triple.

For a graph with *one* kind of node and many relation types (YAGO entities with typed relations), the usual layout is a plain `Data` with `edge_type`, used with `RGCNConv`. `HeteroData` pays off when node types really differ (entities vs. questions vs. documents with different feature sizes).

```python
# run: pyg
import torch
from torch_geometric.data import Data, HeteroData
from torch_geometric.utils import to_undirected, add_self_loops, degree

edge_index = torch.tensor([[0, 1, 2, 2], [1, 2, 0, 3]])   # (2, E), long
edge_type = torch.tensor([0, 1, 0, 2])                     # relation id per edge
data = Data(x=torch.randn(4, 16), edge_index=edge_index, edge_type=edge_type)
print(data, data.num_nodes, data.num_edges, data.is_undirected())

# Typed graphs: give the reverse edge its own relation id (inverse relation).
R = int(edge_type.max()) + 1
ei2 = torch.cat([edge_index, edge_index.flip(0)], dim=1)
et2 = torch.cat([edge_type, edge_type + R])                # R original + R inverse = 2R types
print(ei2.shape, et2.tolist())

# to_undirected keeps ONE type id per edge (reverse edge copies it) and coalesces duplicates
ei_u, et_u = to_undirected(edge_index, edge_attr=edge_type, num_nodes=4, reduce="min")
print(ei_u.shape, et_u.tolist())

ei_s, _ = add_self_loops(edge_index, num_nodes=4)
print(ei_s.shape)
print("in-degree:", degree(edge_index[1], num_nodes=4))    # count by target
print("out-degree:", degree(edge_index[0], num_nodes=4))

h = HeteroData()
h["entity"].x = torch.randn(4, 16)
h["question"].x = torch.randn(2, 8)                         # different feature size is fine
h["question", "mentions", "entity"].edge_index = torch.tensor([[0, 1], [2, 3]])
h["entity", "rel", "entity"].edge_index = edge_index
print(h.metadata())
hom = h.to_homogeneous()                                    # concatenates; adds node_type, edge_type
print(hom.node_type.tolist(), hom.edge_type.tolist())
```

Output:

```
Data(x=[4, 16], edge_index=[2, 4], edge_type=[4]) 4 4 False
torch.Size([2, 8]) [0, 1, 0, 2, 3, 4, 3, 5]
torch.Size([2, 8]) [0, 0, 0, 1, 0, 1, 2, 2]
torch.Size([2, 8])
in-degree: tensor([1., 1., 1., 1.])
out-degree: tensor([1., 1., 2., 0.])
(['entity', 'question'], [('question', 'mentions', 'entity'), ('entity', 'rel', 'entity')])
[0, 0, 0, 0, 1, 1] [0, 0, 1, 1, 1, 1]
```

Gotchas:

- `edge_index` must be `torch.long`, shape `(2, E)`, not `(E, 2)`. `edge_index.t()` is a common fix when loading from a pandas frame.
- `to_undirected` makes the reverse edge reuse the *same* relation id. For typed KGs you usually want separate inverse relation ids (as shown), which doubles `num_relations` in `RGCNConv`.
- `to_undirected` and `coalesce` merge duplicate edges. With `edge_attr` the merge uses `reduce` (default `"add"`), which would sum relation ids. Use `"min"`/`"max"` for ids, or skip it and build the edge list yourself.
- `to_homogeneous` on `HeteroData` zero-pads features of different widths to the widest (observed in 2.8, where the 8-wide `question` rows came out padded to 16). That is rarely what you want. Pass `node_attrs=[]` if you do not need `x` there.
- `degree(index, num_nodes)`: pass `num_nodes`, otherwise the length is `index.max()+1` and trailing isolated nodes vanish.

## 10. Message passing

A GNN layer does, for each target node `i`: compute a message from each neighbour `j` (`message`), combine them with a permutation-invariant reduction (`aggregate`: sum, mean, max), then combine with the node's own features (`update`). In symbols: `x_i' = update(x_i, aggr_{j in N(i)} message(x_j, x_i, e_ji))`.

Built-in layers:

- `GCNConv(in, out)`: symmetric degree-normalised sum over neighbours plus self-loops, one shared weight. Cheap, no relation types.
- `SAGEConv(in, out)`: `W1 x_i + W2 mean_j x_j`. Keeps the node's own features separate from the neighbourhood, and works well with neighbour sampling. Accepts a `(x_src, x_dst)` tuple for bipartite or sampled graphs.
- `GATConv(in, out, heads=H)`: attention weights over neighbours; output is `H * out` wide when `concat=True` (default).
- `RGCNConv(in, out, num_relations, num_bases=None, aggr="mean")`: a separate weight matrix per relation. Forward takes `(x, edge_index, edge_type)`. `num_bases` (or `num_blocks`) shares weights across relations to cut parameters. `FastRGCNConv` has the same signature; per the docs, `RGCNConv` loops over relations (memory-efficient, may use the GPU poorly with many relations) while `FastRGCNConv` does not loop but may use a lot of memory.

```python
# run: pyg
import torch.nn as nn
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, RGCNConv, FastRGCNConv, MessagePassing

torch.manual_seed(0)
N, d, E, R = 10, 16, 40, 5
x = torch.randn(N, d)
ei = torch.randint(0, N, (2, E))
et = torch.randint(0, R, (E,))

print(GCNConv(d, 8)(x, ei).shape)
print(SAGEConv(d, 8)(x, ei).shape)
print(GATConv(d, 8, heads=4)(x, ei).shape)                  # 4 heads * 8 = 32
print(RGCNConv(d, 8, num_relations=R)(x, ei, et).shape)
print(RGCNConv(d, 8, num_relations=R, num_bases=2)(x, ei, et).shape)
print(sum(p.numel() for p in RGCNConv(d, 8, R).parameters()),
      sum(p.numel() for p in RGCNConv(d, 8, R, num_bases=2).parameters()))

# A tiny custom layer: mean of (linearly transformed) neighbour features, plus a residual in update.
class MeanConv(MessagePassing):
    def __init__(self, d_in, d_out):
        super().__init__(aggr="mean")                       # "add", "mean", "max", ...
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, x, edge_index):
        h = self.lin(x)
        return self.propagate(edge_index, x=h)              # calls message -> aggregate -> update

    def message(self, x_j):                                 # x_j: source feature of each edge, (E, d_out)
        return x_j

    def update(self, aggr_out, x):                          # aggr_out: (N, d_out); x kwarg from propagate
        return aggr_out + x

conv = MeanConv(d, d)
out = conv(x, ei)

# check against a hand-written version: mean over incoming edges, then + h
h = conv.lin(x)
manual = torch.zeros(N, d)
for i in range(N):
    src = ei[0][ei[1] == i]
    manual[i] = (h[src].mean(0) if len(src) else torch.zeros(d)) + h[i]
print("custom == manual:", torch.allclose(out, manual, atol=1e-5))
```

Output:

```
torch.Size([10, 8])
torch.Size([10, 8])
torch.Size([10, 32])
torch.Size([10, 8])
torch.Size([10, 8])
776 402
custom == manual: True
```

How the pieces connect. `propagate(edge_index, **kwargs)` looks at the argument names of `message`: a name ending in `_j` is gathered from the source node index, `_i` from the target index, and anything else (like `edge_attr`) is passed as is. `aggregate` then reduces messages per target node. Override `aggregate` only for an unusual reduction; the `aggr=` string covers sum, mean, min, max, and more. Nodes with no incoming edges get zeros from the aggregation, not NaN.

Gotchas:

- Direction: `edge_index[1]` is where the message lands. If your KG triple is `(head, rel, tail)` and you want tails to learn from heads, `edge_index = [head; tail]`. For both directions, add inverse edges.
- `GCNConv` adds self-loops by default; `SAGEConv` does not need them (own features are in the `root_weight` term); `GATConv` adds self-loops by default.
- Stacking layers: put a nonlinearity (`F.relu`/`gelu`) between them, or the stack collapses to one linear map.
- `RGCNConv` weight count is `R * d_in * d_out`; with `R` in the hundreds and `d = 1024` that is huge. Use `num_bases` or a smaller hidden size.
- Over-smoothing and over-squashing: 2 layers is the normal choice on knowledge graphs.

## 11. Scaling to about 521k nodes

Full-batch means every layer processes all `N` nodes and all `E` edges every step. The default message-passing path materialises an `(E, d)` tensor of messages per layer. With `d = 1024` fp32 that is `E * 4 KB`: ten million edges is 40 GB for one layer, plus saved activations for backward. Do the arithmetic with your real `E`. Mini-batch training avoids it: pick seed nodes, sample a bounded neighbourhood around them, and run the GNN only on that subgraph.

**NeighborLoader** (`torch_geometric.loader`, docs: https://pytorch-geometric.readthedocs.io/en/latest/modules/loader.html):

- `NeighborLoader(data, num_neighbors=[f1, f2], input_nodes=seeds, batch_size=B, shuffle=...)`.
- `num_neighbors` has one entry per GNN layer: at most `f1` neighbours of each seed, at most `f2` neighbours of each of those. `-1` means all neighbours.
- The output batch is a `Data` object. Its nodes are ordered **seeds first**: `batch.x[:batch.batch_size]` are the seed rows. `batch.n_id` maps each local row to its global node id (so `n_id[:batch_size]` are the seeds), `batch.edge_index` uses local ids, and any edge-level tensor on `data` (`edge_type`) is sliced to match.
- Size bound: at most `B * (1 + f1 + f1*f2)` nodes for two layers. `B = 512`, `[10, 10]` gives at most 57k nodes (usually fewer, because nodes repeat).
- For `HeteroData`, `input_nodes` is a tuple `('entity', idx)` and `num_neighbors` can be a list or a dict keyed by edge type.
- By default the sampled edges point toward the seeds (`subgraph_type="directional"`). Apply one conv per hop; the deeper layers only need the outer ring. PyG's `trim_to_layer` (see the "Hierarchical Neighborhood Sampling" tutorial, which I did not open) removes unneeded rows layer by layer.

**Precomputed features as `x`.** With a frozen text encoder, `x` is just the `(N, 1024)` array. Two layouts:

1. Put `x` in the `Data` object. The loader slices `x[n_id]` on the CPU every batch and you move the result to the GPU. Simple.
2. Keep the graph topology in the `Data` (no `x`), and keep `x` as a GPU tensor on its own. Index with `x_gpu[batch.n_id.to(dev)]`. The 1 GB fp16 table sits on the GPU, so there is no per-batch host-to-device copy of features. Sampling still happens on the CPU. Cast to fp32 after indexing, not before.

```python
# not run here: NeighborLoader needs pyg-lib or torch-sparse
import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

N, d, E, R = 1000, 16, 5000, 4
data = Data(edge_index=torch.randint(0, N, (2, E)), edge_type=torch.randint(0, R, (E,)), num_nodes=N)
x_all = torch.randn(N, d).half()                      # stays outside Data; on the GPU in real use

seeds = torch.arange(32)
loader = NeighborLoader(data, num_neighbors=[10, 5], input_nodes=seeds, batch_size=8, shuffle=False)

for batch in loader:
    bs = batch.batch_size                             # first `bs` rows are the seeds
    assert torch.equal(batch.n_id[:bs], seeds[:bs])   # (shuffle=False, first batch)
    x = x_all[batch.n_id].float()                     # (n_sampled, d)
    print(x.shape, batch.edge_index.shape, batch.edge_type.shape, bs)
    break
```

What I could and could not check: `envs/gfmrag` has PyG 2.8.0.post1 but neither `pyg-lib` nor `torch-sparse`, and constructing a loader there fails with `ImportError: 'NeighborSampler' requires either 'pyg-lib' or 'torch-sparse'`. So the snippet above is **not run**. The attribute names (`batch_size`, `n_id`, `input_id`, `e_id`, seeds first) are taken from the NeighborLoader docs and from the installed `node_loader.py` source.

Gotchas:

- Install `pyg-lib` or `torch-sparse` first (see the install notes above). Without it `NeighborLoader` does not run at all.
- `num_workers` for the loader is about sampling speed. Start at 0, then 4-8 if the GPU waits on the loader.
- Rows in `n_id` are unique: a node reached by several paths appears once.
- Only the seeds have complete neighbourhoods. Rows past `batch_size` are context; do not compute a loss on them.
- If the number of conv layers exceeds the number of hops in `num_neighbors`, deeper layers see truncated neighbourhoods. `subgraph_type="induced"` keeps every edge among the sampled nodes (PyG 2.8 has no `directed` argument; older code used `directed=False` for this).

## 12. Plugging a GNN node encoder into the retrieval loss

Your loss (section 5) needs vectors for the candidate nodes only: the golds plus the negatives. So use the candidate ids as the seeds. The GNN runs on their sampled neighbourhoods, and the first `len(cand)` output rows are the candidate embeddings. Those go into `q @ z_cand.T`. Query vectors do not go through the GNN.

Residual with a zero-initialised last layer works here too: `z = x_seed + out_proj(gnn(x, edge_index)[:bs])` with `out_proj` zero-init, so step 0 reproduces the frozen baseline. The test is the same as section 8.

Two ways to feed arbitrary per-step candidate sets to a `NeighborLoader`:

- Build the loader over a *fixed* seed list (for example, all training golds shuffled) and let each batch's seeds define the candidates. This is the documented way.
- Per-step candidate sets: construct the loader once with `input_nodes=None` (all nodes), then call it on the ids: `batch = loader(cand_ids)`. `NodeLoader.__call__` is documented in source as "samples a subgraph from a batch of input nodes", and with `input_nodes=None` the positions are the node ids. I read this in the 2.8 source and did not run it. Constructing a new `NeighborLoader` per step is the alternative; I would expect it to be slow on a big graph because the sampler converts `edge_index` to a compressed format, but I did not measure it.

```python
# not run here as written (needs NeighborLoader). The encoder itself was run on a hand-made batch: step 0 equals x.
# Reuses x_all, q, tau, nn, F from earlier snippets.
class GNNEncoder(nn.Module):
    def __init__(self, d, h, num_rel):
        super().__init__()
        self.c1 = RGCNConv(d, h, num_rel)
        self.c2 = RGCNConv(h, h, num_rel)
        self.out = nn.Linear(h, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, edge_index, edge_type):
        h = F.relu(self.c1(x, edge_index, edge_type))
        h = self.c2(h, edge_index, edge_type)
        return x + self.out(F.relu(h))                       # z = x + g(graph); exact baseline at init

enc = GNNEncoder(d, 32, R)
loader = NeighborLoader(data, num_neighbors=[10, 5], input_nodes=None, batch_size=1)  # used via loader(ids)

cand = torch.unique(torch.randint(0, N, (40,)))              # golds + sampled negatives
batch = loader(cand)
x = x_all[batch.n_id].float()
z_all = enc(x, batch.edge_index, batch.edge_type)
z_cand = z_all[:batch.batch_size]                            # rows for the candidates, in `cand` order
logits = q @ z_cand.T / tau                                  # then the section-5 loss
```

**Ranking time: all nodes.** At evaluation you need `z` for every node. Do it layer by layer: for layer 1, loop over all nodes in batches with one-hop, all-neighbour sampling (`num_neighbors=[-1]`), compute layer 1 on each batch and store the first `batch_size` output rows into a `(N, h)` buffer. Then layer 2 reads that buffer. Each layer only ever touches one hop, memory stays bounded by the batch, and it is exact (no sampling noise), unlike running the sampled 2-hop network. For `N = 521k`, `h = 1024`, the buffer is 2.1 GB in fp32, which fits on the GPU.

```python
# not run here: needs NeighborLoader (the layer-wise logic was checked separately, see below)
@torch.no_grad()
def layerwise_inference(layers, x_all, data, bs=4096, device="cpu"):
    x = x_all
    inf_loader = NeighborLoader(data, num_neighbors=[-1], batch_size=bs, input_nodes=None, shuffle=False)
    for i, conv in enumerate(layers):
        out = []
        for batch in inf_loader:
            h = conv(x[batch.n_id].to(device).float(), batch.edge_index.to(device), batch.edge_type.to(device))
            out.append((F.relu(h) if i < len(layers) - 1 else h)[:batch.batch_size].cpu())
        x = torch.cat(out)                                    # (N, h): input of the next layer
    return x
```

The logic of layer-wise inference (conv on the one-hop subgraph, keep the seed rows, feed to the next layer) equals the full-graph forward. I checked that with a hand-made stand-in for the loader batches on a toy graph (see scratch script `layerwise_check.py`):

```
max abs diff: 0.0 allclose: True
```

Gotchas:

- Train with sampled neighbourhoods but evaluate with full-neighbour (layer-wise) inference: the numbers shift. Evaluate a few times with the sampled setup too. A large gap says the fan-outs are too small or the aggregator is sensitive to degree.
- Hub nodes have thousands of neighbours; `-1` at inference can create huge batches. Lower `bs` or cap the fan-out and accept some noise.
- Embeddings of the candidates are computed with their own neighbourhoods in the same step, so candidates that share a neighbour share some computation. That is fine; do not detach.
- Keep the same `z` path (normalise or not) in training and at ranking time.
- The seed-first order and the `batch_size` attribute are the contract. Never assume `n_id` equals your id list without checking that your seeds are unique.

---

## Further reading

Pages I opened while writing this:

- PyTorch "Learn the Basics" (tensors, datasets and DataLoaders, autograd, optimisation loop, save and load): https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- Autograd mechanics (grad modes: `no_grad`, `inference_mode`): https://docs.pytorch.org/docs/2.15/notes/autograd.html
- Automatic mixed precision: https://docs.pytorch.org/docs/2.15/amp.html
- Reproducibility: https://docs.pytorch.org/docs/2.15/notes/randomness.html
- `torch.load`: https://docs.pytorch.org/docs/2.15/generated/torch.load.html
- PyG installation: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
- PyG wheel index: https://data.pyg.org/whl/
- PyG `torch_geometric.loader` (NeighborLoader): https://pytorch-geometric.readthedocs.io/en/latest/modules/loader.html
- PyG `torch_geometric.nn` (conv layer table): https://pytorch-geometric.readthedocs.io/en/latest/modules/nn.html
- PyG, "Scaling GNNs via Neighbor Sampling": https://pytorch-geometric.readthedocs.io/en/latest/tutorial/neighbor_loader.html
- PyG, "Creating Message Passing Networks": https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_gnn.html

Not opened, worth a look: the "Hierarchical Neighborhood Sampling" tutorial, and PyG's `ogbn_products_sage.py` example, which as I remember it does layer-wise inference with `num_neighbors=[-1]`.

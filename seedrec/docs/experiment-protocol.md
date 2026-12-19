# Experiment protocol: seed-node recommendation

How the experiments are run, measured and read. Written 2026-11-10; metrics revised 2026-11-13.

- **Settled**: the task, the arms, the data files (Freya's decisions D1–D7 and the scripts already run)
  and the metric family: Hits, Recall and F1 at 1, 5, 10 and 20, and MRR (Freya, 2026-11-13). F1 is the
  F1 of the top-k set against the golds, not of generated answers. Recall@20 over all golds chooses
  checkpoints and settings. The metric definitions in section 5 and the reading rules in section 6 are
  confirmed as written (Freya, 2026-11-13).
- **Proposed**: the harness layout and file formats in section 4. These are Claude's suggestions. Change
  them freely, but keep whatever you choose identical for every arm.
- Paths are relative to this folder, `seedrec/`.

## 1. What is being tested

GraphRAG retrievers pick their start nodes by entity recognition followed by embedding linking. This
project instead ranks all KG nodes for a question, as a recommender ranks items for a user.

**The bar**: the full method (arm VI) beats trained text retrieval (arm T1) on hinted and unmentioned
golds, at the same list budget and node dimension. The final comparison is against GFM-RAG's own
linker (arm B1).

| Term | Meaning |
|---|---|
| Seed | A KG node handed to the graph retriever as a starting point |
| Gold | For one question: a supporting entity or the answer |
| Role | How the question refers to a gold: `answer`, `named` (a name of it occurs), `hinted` (a capitalised word shares a stem with its name, e.g. "Nigerian"), `unmentioned` |
| Pool | The 521,438 entities that are ranked |
| Arm | One configuration of the system that is evaluated |
| List budget *n* | How many nodes an arm may return per question |
| Variant | A rewording of the questions: `orig`, `sub_one`, `sub_all`, later `conv` |
| Slice | A subset of gold slots sharing a property (role, unseen, hop depth, ...) |
| Popular | The first 100 entities of `entities.tsv` |
| Unseen | An entity with `train_golds` = 0 |

## 2. Data

Everything is under `data/version_4.5/`. The scripts that built it are in `data/`.

| File | One line per | Fields |
|---|---|---|
| `data/yago-facts.ttl`, `data/yago-beyond-wikipedia.ttl` | fact | Every fact whose subject is a pool entity. Among pool entities: 2.98M facts, 62 predicates |
| `data/yago-taxonomy.ttl`, `data/yago-schema.ttl` | | Class hierarchy and schema, whole |
| `qa/{train,validation,test}.jsonl` | question | `split`, `id`, `subset`, `question`, `answer`, `facts`, `golds[entity, role, span, hops, predicates]` |
| `qa/{validation,test}.sub.jsonl` | question and variant | The same, plus `variant` and `golds[].substituted` |
| `qa/entities.tsv` | entity | `entity`, `train_golds`, `homonyms`; sorted by `train_golds`, so line order is the popularity ranking |

A question is identified by (`split`, `id`); ids restart at 0 in each split.

| Use | Questions |
|---|---|
| Training | `train` rows with `subset` true (50,418) |
| Choosing settings and checkpoints | `validation` rows with `subset` true (1,980) |
| Reading results while exploring | `test` rows with `subset` true (4,986) |
| Reported numbers | all 40,000 `test` rows, once per arm at the end |

`train_golds`, and with it "unseen" and "popular", is counted on the training subset. If the training
set changes, change `SUBSET` in `build_qa.py` and re-run `build_qa.py`, `build_entities.py` and
`build_sub.py`.

## 3. Arms

| Arm | Node side | Query side | Isolates |
|---|---|---|---|
| B0 | popularity ranking | none | bias floor |
| B1 | GFM-RAG's NER + linker | none | status quo |
| T0 | frozen text vectors | frozen, one vector | the text encoder |
| T1 | text + trained residual | trained, one vector | training |
| T1-cls | T1 plus a class head trained as an auxiliary loss | trained, one vector | classes as a training signal |
| T1-clsq | as T1-cls | one vector, plus a class query | class match in the score |
| I-K | as T1 | K intents (K = 2, 4, 8) | intents alone |
| V | four views fused, partitioned | one vector | views alone |
| V-loo (×4) | V minus one view | one svector | which view pays |
| VI | four views fused | K intents with view gates | the proposal |
| VI-lin, V-cat | linear heads; concatenation at 4d | as VI | fusion form and size |
| VI-pred | as VI | plus predicate supervision | supervised intents |

**Class head (T1-cls, T1-clsq).** Uses classes as a training signal, following JOIE
[1]: a mapped class space with class negatives is shown to beat a shared one across entities + classes.

Views: | Semantic (text) | Local Topology (L-layer GNN) | T-Box (taxonomy and schema signature) |

- *Map*: a linear P_c takes the node vector z_v to a class space of size d_c, where every class has a vector. z_v keeps
  size d. Default d_c = 128; sweep 64, 128, 256 (JOIE's best was about a sixth of the entity size).
- *Vocabulary*: direct classes with at least 5 members. That is 4,276 of 12,360, and 98.8% of entities have one (98.9% of
  unseen ones). Entities with none skip the class loss.
- *Loss*: L = L_task + λ · L_cls. L_cls is a softmax over the whole vocabulary, target uniform over the node's direct
  classes, on the step's candidate nodes (golds and uniform negatives, so unseen entities get it too). Labels come
  from rdf:type only. λ and d_c are chosen by section 6 rule 1 on seed 0. That metric is over all golds, so it may pick
  λ = 0 even where unseen golds improve; the unseen slices are always reported too.
- *T1-clsq* adds a class query q_c (size d_c) and scores q·z + w·q_c·P_c z, w starting at 0. P_c is linear, so this is
  (q + w·P_cᵀq_c)·z and the node vector stays size d.
- *Control*: T1-cls with class labels shuffled between entities that have the same number of classes. A gain that
  survives it is not about classes.
- *Config*: `loss.class_weight` (λ), `node.class_dim` (d_c), `query.class_query` (T1-clsq on or off).
- *Runs*: T1 and T1-cls, each with logQ on and off, two seeds. Compare within the same logQ setting. T1's run took about
  5 minutes by its file timestamps. T1 has only seed 0 so far.
- These are side arms, outside the 2×2. If T1-cls helps, V's taxonomy head uses the same map and loss.
- *Left out*: rdf:type edges in the GNN (31 class nodes would have over 5,000 members, attached to 57.7% of
  entities); the parent map, since only 6.3% of unmentioned unseen golds have every class under 50 other members;
  HGT-style per-type weights (33 shape-level types) and class-conditioned weights.

Fusion Loss Arms:

| Arm | Definition |
|---|---|
| No Loss | Simply concatenate / add / pool |
| Weighting/Attention | Learn weights/attention scores for averaging over views |
| Contrastive Learning | Align features from different views by maximizing positive pairs and minimizing negative pairs. Cross-attention to combine views or self-attention to correct multiview feature maps |
| Decision Fusion | Combine outputs from multiple views to make a unified decision, and usually merges predictions, scores, or losses at a higher level, as per Section 4.2 of [2]. Each view processes its own embedding, and the outputs are combined either unweighted or with static or dynamic weights |
| Hybrid Fusion | Feature fusion and decision fusion combined at different stages of the learning process. Early: integrate features at an initial stage (contrastive or attention alignment). Late: combine view outputs afterwards (filtering, summing or concatenating), as per Section 4.3 of [2] |

Run No Loss first, then Weighting/Attention. Contrastive Learning is a weighted add-on to the better of those two: it
gave small or mixed gains in KGRec and SMiLE. The floor rule is section 6, rule 9.

Task Loss Arms:

| Arm | Definition |
|---|---|
| Standard InfoNCE/In-Batch Negatives | As trained now: the batch's golds plus 4,096 uniform negatives per step. These are CLIP-style in-batch negatives, not mined for hardness |
| Taxonomic Hard Negatives | Siblings, meaning entities sharing the gold's smallest direct class; cousins (sharing a parent class) come after. Two versions: *all* siblings, and *seen-only* siblings (`train_golds` > 0). KG-valid alternates of the gold are masked (section 5.1). If logQ is on, `log_q` must include the sibling sampler |

Why two sibling versions: 50.5% of T1's wrong nodes ranked above its last found gold share a class with a gold, against
5.1% of the wrong top-20 nodes around missed unseen golds, and 57.7% of sampled siblings of training golds are unseen.
97.8% of sampled training golds have a seen sibling in their smallest class, and 75.0% have at least 8. Read both
versions on the unseen slices.

Post-Processing:
Reranking seeds by ontology validity is not built. Tested offline on the validation subset with the gold predicates given, a
class filter moves Recall@20 from 0.616 to 0.618 for T1 and from 0.453 to 0.458 for B1. Requiring a class pair seen
with a named gold drops T1 to 0.556.

The core result is the 2×2 of {T1, I-K, V, VI}. V-cat is the only arm allowed a larger node vector; it
shows what the single fused vector gives up.

## 4. Harness *(proposed)*

### 4.1 Four programs that talk through files

| Program | Reads | Writes | Runs as |
|---|---|---|---|
| `encode.py` | node text, the questions of every variant | `cache/`: one vector per node and per question | GPU job, once per text encoder |
| `train.py` | `cache/`, the training rows, the KG structure, one arm config | `runs/<arm>/seed<s>/checkpoint.pt` | GPU job, about an hour at most |
| `rank.py` | a checkpoint (none for T0), `cache/`, one question file | one rankings file per split and variant | GPU, minutes |
| `evaluate.py` | rankings files, QA rows, `entities.tsv` | per-gold table, `metrics.json`, ledger lines | CPU |

- The programs live in `harness/`.
- The text encoder is frozen, so it never runs inside the training loop.
- The cache holds `entity_embeddings.npy` and `query_embeddings.npy` (unit length, float16), with
  `entity_ids.csv` and `query_ids.csv` giving their row order. Every array a later program writes per
  entity or per question keeps that row order.
- `rank.py` reads only `id` and `question`. It never loads `golds`, so no gold can leak into a ranking.

### 4.2 The rankings file

This is the one format every arm must produce, baselines included. One file per split and variant, for
example `rankings/test.orig.jsonl`, with one line per question:

```json
{"id": "17", "nodes": ["yago:United_States", "yago:Canada"], "intents": [0, 1]}
```

1. `nodes` holds exactly 50 distinct entity IDs, best first. (The example is shortened.) The metrics read
   the first 1, 5, 10 and 20; the list is longer so that MRR can see past the last cutoff.
2. Each cutoff reads a prefix, so the list must mean the same thing at every length. A multi-intent
   arm interleaves its lists in turn: the best node of intent 0, the best of intent 1, and so on,
   skipping nodes already taken.
3. `intents` is optional and names the intent that supplied each node. It feeds the collapse diagnostic.
4. B1 may return fewer than 50 nodes if the linker cannot fill the budget. Report its list length with
   its numbers.

### 4.3 Arms are config files

Hydra is installed and is what GFM-RAG's workflows use. One base config holds the defaults and each arm
is a short file that overrides them:

```yaml
# conf/config.yaml
defaults:
  - _self_
  - arm: T1
seed: 0
budget: 50
node:  {views: [text], fusion: none}
query: {intents: 1, view_gates: false}
loss:  {predicate_weight: 0.0}
hydra:
  run:
    dir: runs/${name}/seed${seed}
```

```yaml
# conf/arm/VI.yaml
# @package _global_
name: VI
node:  {views: [text, taxonomy, relational, schema], fusion: partitioned}
query: {intents: 4, view_gates: true}
```

`python train.py arm=VI seed=1` then runs that arm. A leave-one-out arm is the same file with a shorter
`views` list. No arm has its own copy of the training code.

### 4.4 Two model parts with fixed outputs

| Part | Output | Chosen by |
|---|---|---|
| Node encoder | one matrix, nodes × d | `node.views`, `node.fusion` |
| Query encoder | K vectors of size d per question | `query.intents`, `query.view_gates` |

Scoring is an inner product between a query vector and the node matrix. Two rules follow from the
method:

- **Step 0 equals T0.** The last layer of every trained residual starts at zero, so an untrained arm
  must return T0's rankings exactly.
- **Equal d.** All arms that are compared share the node dimension d, which is the text encoder's
  output size. V-cat is the stated exception.

### 4.5 One folder per run, one ledger for all runs

```
runs/VI/seed0/
  .hydra/config.yaml          the resolved config (Hydra writes it)
  meta.json                   git commit, date, text encoder, size and date of each data file
  checkpoint.pt
  rankings/test.orig.jsonl    one per split and variant
  results/test.orig.parquet   the per-gold table (section 5)
  metrics.json
ledger.jsonl                  one line per run, split and variant: arm, seed, commit, metrics
```

Give this folder its own git repository, as `jointRAG/` has. Without a commit hash in `meta.json`, a
number cannot be traced to the code that produced it. Every results table in a paper or talk should be
a query over `ledger.jsonl`, never numbers copied by hand.

## 5. Metrics

`evaluate.py` first builds the **per-gold table**: one row per question and gold.

| Column | From |
|---|---|
| `split`, `variant`, `id`, `entity`, `role`, `substituted`, `hops`, `predicates` | the QA row |
| `train_golds`, `homonyms`, `popular` | `entities.tsv` |
| `rank` | position of the entity in `nodes`, starting at 1; empty if absent |
| `intent` | the intent that supplied it, if the arm has intents |

Every metric is computed from this table, so a new slice never needs a new run.

### 5.1 Over all golds

A test question has 4.2 golds on average (its supporting entities and the answer), so each metric needs
a stated reading. Each is computed per question and then averaged over questions, for k = 1, 5, 10, 20.

| Metric | Per question |
|---|---|
| Hits@k | 1 if at least one gold is in the top k, else 0 |
| Recall@k | Share of the question's golds that are in the top k |
| Precision@k | Number of golds in the top k, divided by k |
| F1@k | Harmonic mean of Precision@k and Recall@k |
| MRR | 1 / rank of the first gold in the list; 0 if the list holds none |
| Full coverage@k | 1 if every gold is in the top k (kept from the plan) |

- **Ceilings.** The number of golds caps some of these whatever the system does. On test the best
  possible mean F1 is 0.393 at k = 1, 0.892 at 5, 0.589 at 10 and 0.347 at 20, and the best possible
  Recall@1 is 0.247. Compare F1 between arms at one k, never across k.
- **A gold outside the candidate set is a miss.** It stays in the denominator.
- **B1** returns a set of its own size. Report F1 on that set next to its F1@k.
- **Answer or valid alternate** *(side metric, never used to select)*: AnswerAlt@k is 1 if the answer, or an alternate
  answer, is in the top k. An alternate is a pool entity, not itself a gold, that satisfies every supporting fact
  containing the answer with the other golds held fixed; facts with a literal value are ignored. Report it
  for questions with 0, 1 to 50, and more than 50 alternates, because with many alternates it is easy to hit. On the
  validation subset 42.8% of answers have at least one, so plain answer recall counts valid answers as misses. A
  `build_alternates.py` (not written) would store them.

### 5.2 Per role and per slice

Decision D1 scores every gold by its role. For a role, or any other slice of golds, Hits@k, Recall@k
and MRR are computed with two changes:

1. Only the golds in the slice count as golds.
2. The question's other golds are first removed from the list. This is the "filtered" rank used in
   knowledge-graph link prediction. Without it an unmentioned gold could almost never be Hits@1,
   because a named gold rightly sits above it.

The average runs over the questions that have a gold in the slice. F1 is reported over all golds only.

- **Slices**: role; popular or not; seen or unseen; hop depth (1, 2, 3 or more, not connected); homonym;
  predicate; variant; substituted or not.
- **Diagnostics for multi-intent and multi-view arms**: share of golds supplied by each intent
  (collapse); mutual information between intent and predicate; entropy of the view gates; probe gap
  (how much better a view head predicts its own view than another).
- **Diagnostic for T1-clsq**: share of unseen golds with a class in the question's top-50 classes under q_c. Untrained
  class prototypes reach 44.0% for unmentioned unseen golds, and those 50 classes hold 4.2% of the pool.
- **Downstream check, later**: expand the top *n* seeds by one hop and report the share of supporting
  facts reached, against B1's seeds.

## 6. Rules for reading results

Fix these before the first trained arm produces a number.

1. **Selection metric** (Freya, 2026-11-13): Recall@20 over all golds on `orig` questions. Checkpoints and
   settings are chosen by it and by nothing else. It counts every gold without singling out a role. MRR
   and Hits@1 look only at the first gold found, which is expected to be a named one in most questions
   (not yet measured), so they would move little between arms.
2. **Choose on validation only.** The test subset may be read while exploring but never decides
   anything. The full test split is run once per arm, for the reported numbers.
3. **Floors first.** B0 and T0 are in the ledger before any trained arm is read.
4. **Noise floor.** T1 and VI run with two seeds. A difference smaller than the gap between two seeds
   of the same arm is not a difference.
5. **Paired comparison.** To compare two arms, resample the questions with replacement (1,000 times),
   recompute the difference on the same resampled questions, and report the middle 95% of those
   differences.
6. **Hinted.** United States is 27.9% of hinted test golds and 66.9% of them are popular, so hinted
   recall is read only with popular removed. In the test subset that leaves 413 golds; read hinted
   sub-slices on all 40,000 validation rows.
7. **Variants.** Read `sub_one` before `sub_all`: 85.6% of `sub_all` test questions have no named gold
   left and many are unanswerable as written.
8. **Class head.** Read T1-cls against T1 on unmentioned unseen Recall@20, named Recall@20 and all-golds Hits@1. In JOIE,
   two of the three scorers gained Hits@10 but lost Hits@1 on YAGO26K-906, so recall alone can mislead. It counts as
   helping only if unmentioned unseen Recall@20 gains more than the two-seed gap and its paired interval excludes 0,
   while named Recall@20 and Hits@1 do not drop by more than the two-seed gap.
9. **Fusion floor.** A fusion arm that falls below T1 on named Recall@20 by more than the two-seed gap is a failure. In
   MultiKE without seed pairs, the fused vector scored 58.46 Hits@1 on DBP-YG against 83.60 for the name view alone.

## 7. Build order

Each step adds one piece, and each has a check that tells you the piece works before the next is built.

| Step | Arm | New code | Check |
|---|---|---|---|
| 1 | B0 | `evaluate.py` | Per-gold table: with a 100-node list on all test rows, the share of gold slots with `rank` ≤ 100 is 23.6% named, 66.9% hinted, 25.3% unmentioned, 14.6% answer (printed by `build_entities.py`). Metrics: a ranking that lists each question's golds first gives Hits@k = 1, MRR = 1, exactly the ceilings in section 5.1, and Hits@1 = 1 for every role |
| 2 | T0 | `encode.py`, `rank.py` | Named golds rank high; no reference number exists yet |
| 3 | T1 | `train.py` | Rankings before the first update equal T0's; training on 100 questions and evaluating on the same 100 approaches 100% recall |
| 3b | T1-cls, T1-clsq | class table, class map and class loss; needs no GNN | λ = 0 and w = 0 reproduces T1's rankings; step 0 equals T0; the class labels come from rdf:type only |
| 4 | I-K | multi-intent query encoder | K = 1 reproduces T1 |
| 5 | V, V-loo | fused node encoder | `views: [text]` reproduces T1 |
| 6 | VI, VI-lin, V-cat, VI-pred | view gates, fusion forms, predicate loss | `predicate_weight: 0` reproduces VI |

B1 needs only an adapter from the linker's output to a rankings file, so it can be added any time after
step 1.

The pattern in steps 4 to 6 is worth keeping for anything added later: a new component with its switch
off must reproduce the arm it was added to.

## 8. Checks that run every time

- **Smoke config**: 200 questions and 5,000 nodes on CPU in under a minute. Run it before every job
  submission.
- **At start-up**: every training row has `split` = train and `subset` true; the pool has 521,438
  entities; every rankings line has 50 distinct nodes from the pool.
- **Per comparison**: both arms have the same *n* and the same d.

## 9. Measurements before training (E0)

| | Measurement | Status | Needs |
|---|---|---|---|
| E0.1 | Benchmark entities and supporting facts found in the filtered KG | Done: 100% of both | |
| E0.2 | Are the golds of one question spread out in text space? | Open | the cache |
| E0.3 | Floors: B0 and T0 per role | Open | build steps 1 and 2 |
| E0.4 | What each view can reach among unmentioned golds | Done 2026-11-22 (read-only probe, unmentioned unseen golds of the validation subset; the KG includes the supporting facts): within 1 hop of B1's top-1 links 61.8% (control 0.9%, median 342 candidates); taxonomy 40.4% (control 12.4%); predicted schema signature 93.7% (control 55%) | |
| E0.5 | Status quo: B1 on a 2,000-question test sample | Open | the B1 adapter |
| E0.6 | Role-tagger audit, including named-by-alias slots | Open | a blind reader |

## 10. Open items

- 792 of the 521,438 pool entities have no row in `cache/entity_ids.csv` (measured 2026-11-13), so no
  arm can retrieve them: 61 test golds in 61 questions (0.15%).
- `cache/query_ids.csv` holds `id` only, and ids repeat across splits. The split is known from the row
  position alone (train, then test, then validation). Freya will add a column for it. The `sub` variants
  are not encoded yet.
- The `conv` variant (conversational rewrite by gemma4) is not built.
- B1 adapter: GFM-RAG's ColBERT linker returns index strings keyed by mention, not entity IDs. The
  proposed adapter design is in `docs/b1-adapter-plan.md` (2026-11-15).
- Variants for the training split are not built; they are needed only if an arm trains on them.
- Class head: whether to weight classes by frequency (the largest has 50,106 members), and the values of λ and d_c.
- `build_alternates.py` is needed for AnswerAlt@k and for masking sibling negatives.


## Bibliography
[1] [2103.08115](https://arxiv.org/abs/2103.08115)
[2] [2025/1197](https://doi.org/10.24963/ijcai.2025/1197)
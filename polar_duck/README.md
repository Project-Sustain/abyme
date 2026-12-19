# polar_duck: replication of "Polar Ducks and Where to Find Them"

Replication of the entity-disambiguation model **Duck** (Atzeni et al. 2023, arXiv 2305.12027, "Polar Ducks and Where to
Find Them: Enhancing Entity Linking with Duck Typing and Polar Box Embeddings"). The paper has no official code, so
everything here is written from the paper text (a saved copy is in this directory). Three arms, one seed each:
`duck` (polar boxes), `cartesian` (BoxE-style boxes), `notypes` (bi-encoder only).

**Outcome (closed 2026-12-14).** At 1M of 9M BLINK pairs the paper's central claim does not replicate: duck typing adds
+0.19 average F1 (95% CI [−0.38, +0.75]), not +4.1. Reproduced: the no-types baseline (84.8 vs 85.2), Pershina
candidates (94.4/97.0 vs 94.3/96.4), the no-candidate drop, polar ≥ cartesian, and the Wikidata relation-set prior
(Table 5). In our runs the boxes learn relation popularity rather than type: the entity vectors share one dominant
direction (so their polar angles barely vary), and so do the frozen relation vectors that parametrise the boxes (mean
pairwise cosine 0.989), so all boxes start nearly identical. Standardising the entity side helps but does not fix it.
This is a failure of our reconstruction, not evidence against the method: the paper's Table 4 shows working boxes, and
untested differences remain (1/9 of the training data, the relation-vector setup, the piecewise reading of the
distance, the ≥5-relations rule, one seed). Details under Results and Diagnosis.

## Layout (run everything from `fturner/`, the folder that holds `abyme/`)
- `train.py` stages s1, s2, s3, aida (Hydra: `arm=... stage=...`); also the load/encode helpers the others reuse.
- `model.py` bi-encoder, relation encoder. `duck.py` boxes and the Duck loss. `data.py` tokenising and batch building.
- `mine.py` full-KB encode and hard-negative mining. `eval.py` the six test sets (variants `cand`, `pershina`, `nocand`).
- `qualitative.py` the paper's box/entity tables. `report.py` results table and paired bootstrap from `runs/ledger.jsonl`.
- `conf/` Hydra config (`arm/`, `stage/`). `prep/` data preparation (`SOURCES.md` lists every input). `jobs/` SLURM files.
- `test_*.py`, `prep/test_*.py`: plain assert scripts, run as `python -B -m abyme.polar_duck.test_x`, each prints `ok`.
- Data lives in `/s/chopin/f/proj/fineET/fturner/data/duck`; runs in `abyme/polar_duck/runs/<arm>/seed0/<stage>/`.

## Pipeline, in order
Python is `$ROOT/envs/seedrec-cu130/bin/python -B` (call it directly), `ROOT=/s/chopin/f/proj/fineET/fturner`, with
`HF_HOME=$ROOT/.cache/huggingface XDG_CACHE_HOME=$ROOT/.cache`.

1. Downloads, resumable, groups of `prep/fetch.sh` (about 208 GB for the default groups; `SOURCES.md` has sizes):
   `bash abyme/polar_duck/prep/fetch.sh small kilt blink wikidata model refined`
2. Prep, from `fturner/`: `python -m abyme.polar_duck.prep.kilt`, then `.blink` and `.evalsets` (both need `entities.parquet`),
   then `.priors` (needs the BLINK train sample and `entities.parquet`).
3. Wikidata relations (CPU job, about 3 h):
   `cat $RAW/wikidata/wikidata-20261130-all.json.gz.part{0..3} | pigz -dc | python -m abyme.polar_duck.prep.wikidata`
4. Tests: every `test_*.py` and `prep/test_*.py` (CPU, seconds); `bash abyme/polar_duck/jobs/test_chain.sh` runs the whole
   job chain on toy data (CPU, a few minutes).
5. GPU smoke (1 h, one A100): `sbatch abyme/polar_duck/jobs/smoke_gpu.sbatch`. It reports s/step and peak memory with
   `grad_ckpt` false and true, encode entities/s and the driver. Re-check the runtimes below against it; the plan's
   cut order if it does not fit: subsample to 600-700k pairs, then mining keys restricted to training entities plus all
   candidates, then stage 3 to about 600 steps. Never cut the Duck loss, the 512-token stage-3 mentions or the effective batch.
6. All arms: `bash abyme/polar_duck/jobs/submit.sh` (default `duck cartesian notypes`; or name arms). Per arm it chains
   J1 -> J2 -> J3 with `--dependency=afterok`, one A100 each, 10 CPUs, 120 GB, `gpu_short` (10 h cap). The commands
   live in `jobs/chain.sh` (functions `j1 j2 j3`); logs go to `runs/slurm/`.
7. Results: `python -m abyme.polar_duck.report` (optionally `--runs`, `--seed`).

Expected runtimes per arm (plan estimates, before the smoke job): J1 about 2-2.5 h (relations, stage 1); J2 about 3.5 h
(encode and mine the 5.9M-entity KB, stage 2); J3 about 4-5 h (mine, stage 3, AIDA fine-tune, eval; the Duck arm also
does the full-KB encode for the no-candidate eval and the qualitative tables). That is 9-10 GPU-h per arm; the three
arms run side by side, so about 10-11 h wall time.

## Deviations and choices
- Training data: 1M of the 9M BLINK pairs (uniform sample).
- One A100 stands in for the paper's 8-GPU gathered batch: 128 mentions and at most 256 entities in stages 1-2. Stage 3
  uses micro-batch 32 x gradient accumulation 4 and no entity cap, because the paper's cap contradicts 4 x (1+5+3).
- Stage 3 runs 1,100 optimizer steps (the paper's 10k x 1/9).
- Warmup is 7% of each stage, then constant LR; the optimizer is fresh at each stage.
- Validation: acc@1 of 10k BLINK-dev mentions against their golds plus 50k random entities, 8 times per stage.
- BoxE distance is per dimension. The polar conversion uses atan2 (same angles, finite gradients). `abs()` is applied to
  the last dimension in all arms.
- Negative boxes are sampled (multinomial), not RotatE-weighted. The >=5-relation rule masks only the Duck terms in
  stages 1-2.
- R(e) is all claim properties of the Wikidata 2026-11-30 dump (the paper's dump date is unknown). Relation text is the
  tokenizer pair (label, description) through frozen pretrained RoBERTa-large, [CLS] vector.
- Reserved tokens [START]/[END]/[ENT] are initialised to the mean embedding. Stripped contexts follow the RoBERTa
  spacing rule: the mention always starts a word, the right context too unless it starts with closing punctuation.
- KILT entity text is the first 2,000 characters of the body.
- Hard negatives are mined entity to entity over all KILT entities; the top 10 are stored and 3 (stage 2) or 5 (stage 3)
  are sampled.
- AIDA fine-tune: lr 1e-6, 5 epochs, best epoch by AIDA-dev candidate accuracy, hard negatives from the s2 mining.
- ReFinED priors use NFKD ascii-folding instead of unidecode.
- Evaluation uses GENRE's candidate lists mapped to KILT ids by exact title; unresolved golds are kept and counted
  wrong. Pershina candidates are joined to GENRE AIDA-test by position over documents 1163-1393.
- One seed per arm, so polar vs cartesian (+0.4 in the paper) is reported as non-inferiority only, with no claim of superiority.

## Results
Runs finished 2026-12-06 (1M BLINK pairs, RoBERTa-large, one seed per arm). Output of `python -m polar_duck.report`:

| Method | | AIDA | MSNBC | AQUAINT | ACE2004 | CWEB | WIKI | Avg |
|---|---|---|---|---|---|---|---|---|
| Duck (Wikipedia) | ours | 87.3 | 91.0 | 85.6 | 86.0 | 74.0 | 86.2 | 85.0 |
| | paper | 91.0 | 95.1 | 91.3 | 95.4 | 76.9 | 86.1 | 89.3 |
| w/o types (Wikipedia) | ours | 86.4 | 92.2 | 85.6 | 83.7 | 74.1 | 87.1 | 84.8 |
| | paper | 85.0 | 93.1 | 87.5 | 87.5 | 73.6 | 84.5 | 85.2 |
| cartesian (Wikipedia) | ours | 81.1 | 93.0 | 85.3 | 87.9 | 73.8 | 86.6 | 84.6 |
| | paper | 90.6 | 94.9 | 91.3 | 95.0 | 76.5 | 85.1 | 88.9 |
| w/o candidate set (Wikipedia) | ours | 80.0 | 87.0 | 76.6 | 82.5 | 64.1 | 80.4 | 78.4 |
| | paper | 87.4 | 89.9 | 85.2 | 88.8 | 69.1 | 82.0 | 83.7 |
| Duck (fine-tuned) | ours | 94.4 | 91.5 | 85.0 | 87.9 | 76.1 | 85.6 | 86.8 |
| | paper | 93.7 | 94.6 | 91.3 | 95.0 | 78.2 | 85.9 | 89.8 |
| w/o types (fine-tuned) | ours | 93.4 | 92.2 | 85.1 | 86.4 | 76.5 | 85.9 | 86.6 |
| | paper | 89.1 | 92.5 | 87.4 | 87.1 | 74.9 | 83.8 | 85.8 |
| cartesian (fine-tuned) | ours | 93.1 | 92.2 | 86.7 | 86.4 | 76.1 | 83.4 | 86.3 |
| | paper | 92.1 | 94.0 | 90.6 | 95.4 | 77.5 | 85.5 | 89.2 |
| w/o candidate set (fine-tuned) | ours | 92.3 | 88.4 | 76.5 | 89.5 | 69.5 | 80.8 | 82.8 |
| | paper | 90.9 | 90.5 | 86.3 | 89.2 | 71.1 | 81.9 | 85.0 |

Pershina candidates, AIDA (Table 2)

| Model | ours | paper |
|---|---|---|
| Duck (Wikipedia) | 94.4 | 94.3 |
| Duck (fine-tuned) | 97.0 | 96.4 |

Paired mention-level bootstrap (1000 resamples, seed 0): mean difference in F1 points [95% CI]

| Comparison | Model | AIDA | MSNBC | AQUAINT | ACE2004 | CWEB | WIKI | Avg |
|---|---|---|---|---|---|---|---|---|
| Duck - notypes | Wikipedia | +0.94 [+0.18, +1.65] | -1.22 [-2.90, +0.30] | +0.00 [-1.51, +1.38] | +2.33 [+0.00, +5.06] | -0.07 [-0.52, +0.38] | -0.86 [-1.45, -0.34] | +0.19 [-0.38, +0.75] |
| Duck - notypes | fine-tuned | +0.98 [+0.56, +1.41] | -0.76 [-1.98, +0.61] | -0.14 [-1.38, +0.97] | +1.56 [-0.39, +3.89] | -0.47 [-0.87, -0.07] | -0.26 [-0.76, +0.25] | +0.15 [-0.30, +0.61] |
| Duck - cartesian | Wikipedia | +6.22 [+5.28, +7.14] | -1.98 [-3.66, -0.30] | +0.28 [-1.51, +2.20] | -1.95 [-4.67, +0.39] | +0.18 [-0.29, +0.65] | -0.37 [-0.98, +0.19] | +0.40 [-0.25, +1.04] |
| Duck - cartesian | fine-tuned | +1.34 [+0.82, +1.87] | -0.76 [-2.29, +0.76] | -1.65 [-3.16, -0.28] | +1.56 [-0.01, +3.50] | -0.05 [-0.56, +0.40] | +2.27 [+1.64, +2.84] | +0.45 [-0.02, +0.96] |

Qualitative (duck arm, stage 3; `runs/duck/seed0/s3/qualitative.md`): Table 5 (relation-set Hamming neighbours) matches the paper; Tables 4/6/7 do not: the same hub entities (e.g. Jack Skellington) are closest to every box, and every entity's closest boxes are the same generic ones.


## Diagnosis (2026-12-14)
Probe of the duck arm's stage-3 vectors and boxes (`agents/scratch/duck-probe/probe.py`, numbers in `results.md` there):
- Entity vectors are anisotropic: norm 31.25 ± 0.007; five coordinates (632, 915, 1024, 548, 1022) hold 97.4% of the
  energy, the shared mean direction 98.5%. Polar angles are therefore π/2 ± 0.004 in dims 1–~700; only 23 of 1,023
  angles vary by more than δ_min = 0.1 rad, and the early boxes collapse to minimum width.
- The boxes encode popularity, not type: ranking each entity's true relations among all 12,642 boxes gives MAP 0.16,
  below a relation-frequency ranking (0.34–0.39). Hub entities near the population centroid are closest to every box.
- 79% of the no-types arm's errors pick an entity with a different relation set (Jaccard < 0.3); the duck arm fixed
  508 and introduced 569.

Short matched test (stage 1, 200k pairs, same seed; `jobs/short_test.sbatch`, table in
`agents/scratch/duck-probe/short_test.md`): `duck_std` (arm `duck_std`, per-coordinate standardisation with running
stats before the polar conversion, box path only) raises box MAP 0.043 → 0.086 and true-relation containment 6.8% →
26.9% at equal BLINK-dev accuracy (0.909 vs 0.908), but stays far below the frequency ranking (0.380) and one entity is
still among the 10 closest to 10,807 of 12,642 boxes. Standardising alone does not make the boxes type-discriminative.

Suspect tests (2026-12-15; `jobs/suspects.sh`, 200k-pair s1 runs, one variable each, table in
`agents/scratch/duck-probe/short_test.md`). Seed noise (duck vs seed1): box MAP 0.043 vs 0.038.

| run | box MAP | true / false fully inside | distinct hub entities (top hub's boxes) | BLINK-dev |
|---|---|---|---|---|
| duck (paper reading) | 0.043 | 6.8% / 0.37% | 92 (12,415) | 0.909 |
| seed1 (noise reference) | 0.038 | 5.2% / 0.30% | 78 (12,595) | 0.910 |
| duck_std (entity side standardised) | 0.086 | 26.9% / 0.71% | 249 (10,807) | 0.908 |
| rel_std (relation vectors standardised) | **0.212** | 47.7% / 0.84% | 2,239 (4,474) | 0.906 |
| both_std (both) | 0.207 | 60.7% / 1.22% | 3,042 (4,200) | 0.907 |
| whole_box (literal whole-box distance) | 0.140 | 0.01% / 0.00% | 208 (12,165) | 0.912 |
| filter5 (≥5-relations as data filter; drops 4.4%) | 0.046 | 6.3% / 0.54% | 124 (11,823) | 0.910 |

Frequency-ranking baseline: MAP 0.380. The near-identical frozen relation vectors are the dominant suspect:
standardising them gives 5× the box MAP (≈40× seed noise) and breaks the hub collapse at equal BLINK-dev accuracy. No
variant reaches the frequency baseline at 200k pairs (the paper-reading run went 0.043 → 0.167 from 200k pairs to the
full chain). Whether better boxes lift disambiguation F1 needs a full three-stage arm.

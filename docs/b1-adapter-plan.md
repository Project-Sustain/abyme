# B1 adapter: implementation plan

Written 2026-11-15 by Claude for Freya; the decisions are in section 9.

**Status (2026-11-15):** a subagent wrote the code for sections 4–6 and build step 1, at Freya's request:

- `encode.load_encoder()`;
- `harness/check_encoder.py`;
- `models/gfmrag_ner/process_qa.py`, `conf/arm/B1.yaml`;
- `base_url`, `num_predict` and `temperature` passed through `LLMNERModel`.

The three `evaluate.py` changes of section 7 are also in:

- `subset: false` in `config.yaml`, with a `.subset` suffix on the results files;
- a `setf1` metric;
- `list_length` and `subset` in each ledger line.

Both offline tests pass (`python -m models.gfmrag_ner.test_process_qa`, `python -m harness.test_evaluate`).
A full-split B0 run reproduces the existing ledger line's `all/` metrics. Not run yet: anything that
needs the GPU, Ollama or the cache arrays (build steps 1–5).

B1 is GFM-RAG's own seed selection: an LLM lists the entities named in the question (NER), and a linker
maps each name to KG nodes (EL). The adapter turns that into a rankings file (protocol section 4.2), so
`evaluate.py` scores it like any other arm.

## 1. Where it lives

**Recommendation:** keep NER out of `encode.py`, and don't have `encode.py` inject encoders into model
code. Instead:

- B1 keeps its own entry point, `models/gfmrag_ner/process_qa.py`, as B0 does with `baselines.py`.
- Its steps hand each other files, like the rest of the harness.
- The linker takes its vector store as an input, as the TODO in the stub suggests. For the dense linker,
  that store is `encode.py`'s cache.
- `encode.py` gains one function, `load_encoder()`, which the dense linker imports. That way the mention
  vectors come from the same encoder settings as the cached entity vectors.

```
questions ──run_ner──▶ cache/ner/<split>.<variant>.<ner_tag>.jsonl        (Ollama, slow, resumable)
                          │
 entity store ────────────┤  dense:   cache/entity_embeddings.npy  (encode.py, already built)
                          │  colbert: cache/pylate/...            (built once from ID names)
                          ▼
                        link ──▶ cache/links/<split>.<variant>.<ner_tag>.<linker>.jsonl
                          │
                        merge ──▶ runs/<arm>/seed0/rankings/<split>.<variant>.jsonl
                                                          │
                                             evaluate.py (envs/seedrec)
```

Each step skips its work if its output file exists, so one command (`python -m
models.gfmrag_ner.process_qa arm=B1 ...`) runs only what is missing.

Why not put NER in `encode.py`:

| | `encode.py` | B1's NER |
|---|---|---|
| Environment | `envs/seedrec`. It has no gfmrag, langchain or pylate (checked today) | `envs/gfmrag` holds all three |
| Output | vectors | text: mention lists, raw replies, thinking traces |
| Must be redone when | the text encoder changes | the LLM, prompt or think flag changes |
| Cost | about 16 min, deterministic | one LLM call per question through an Ollama server; seconds per call not yet measured |

With both in one program, every NER change would rerun the 520k entity encodes, unless that program
grew flags to skip parts.

Why not inject: injection turns the dependency around, since `encode.py` would have to know every
model's `process_qa`. No arm other than B1 uses NER, so that interface would serve one caller. If a later
arm needs mentions, it can read B1's NER file.

## 2. Numbers behind the choices

- **Index ID names, not labels.** This comes from a probe run today on the 21,121 golds of the test
  subset. GFM-RAG cleans every string before indexing (lower case; anything outside `A-Za-z0-9` becomes a
  space). After that cleaning:
  - If the index holds the English label, 10.6% of named golds share their string with another pool
    entity. The linker gives them identical index entries, so even a perfect mention ties.
  - With ID names ("Ted (film)"), the share drops to 0.7%.

  `encode.py` already uses the ID name on its "Name:" line, so both linkers see the same name.
- **Reach.** NER can only find golds the question names or hints at: 59.7% and 7.2% of the non-answer
  golds on test. Unmentioned golds (33.1%) and the answer are found only if a linker happens to list them
  among a mention's candidates.
- **Environment.** `envs/gfmrag` has sentence-transformers 6.2.0 and transformers 5.22.2, which load
  Qwen3-Embedding, so the whole of B1 runs there. It imports gfmrag from the `gfm-rag/` working tree.
  There, the linker, `utils.py` and the NER base class differ from commit b3e4321 only in file mode, so
  importing them is the same as running the shipped code.
- **The NER server.** Freya serves gemma4 from another cluster node and reaches it through an SSH
  tunnel, so the GPU memory of the node running B1 holds only ColBERT.
- **Not measured yet:** NER seconds per question with think off and on, and the ColBERT index build
  time. Step 2 of section 8 measures both.

## 3. Files

| File | Change |
|---|---|
| `models/gfmrag_ner/process_qa.py` | three functions, `run_ner`, `link`, `merge` (sections 4–6), plus a Hydra `main` |
| `harness/encode.py` | factor the model setup into `load_encoder(model_name)` and use it in `encode()` |
| `harness/evaluate.py` | allow empty lists; evaluate on the `subset` rows; a set-F1 for B1-top1 (section 7) |
| `conf/arm/B1.yaml` | `ner`, `linker`, `merge` keys (section 8) |
| `models/gfmrag_ner/llm_ner_model.py` | none, already done |

Fixes the stub needs:

- `from llm_ner_model import ...` becomes `from .llm_ner_model import ...`, run as a module from
  `seedrec/`.
- `colbert_el_model` is a module. The class is `ColbertELModel`, and it needs `.index(names)` before the
  first call.
- `ner_model(qa["question"])` passes a whole column. NER runs one question per call, on threads.
- The stub hard-codes `think=True`; it moves to the config.
- The stub's `entities` DataFrame should not hold the vectors. Keep them as the cached numpy matrix, with
  `entity_ids.csv` giving the row order. A column of 520k arrays is slow and doubles memory.

## 4. Step 1: `run_ner`

- **Reads** only `id` and `question` (never `golds`), for the rows with `subset` true.
- **Writes** one line per question, appended and flushed as each call returns:
  ```json
  {"id": "17", "mentions": ["ted", "seth macfarlane"], "surface": ["Ted", "Seth MacFarlane"],
   "raw": "{\"named_entities\": [...]}", "thinking": "...", "seconds": 1.8}
  ```
  - `mentions` is `extract()["entities"]`, already cleaned the GFM-RAG way, which is what ColBERT gets.
  - `surface` is the same list taken from `raw` before cleaning (`extract_json_dict(raw)`). The dense
    linker needs it: the cleaning turns "Zürich" into "z rich".
- **File name** carries the setting, for example `validation.orig.gemma4-12b.nothink.jsonl`.
- **Meta file** `<same name>.meta.json` records:
  - the Ollama model digest (`ollama show gemma4:12b`) and the Ollama version;
  - think, temperature (0) and `num_predict`;
  - the source of the prompt: `llm_ner_model.py` from b3e4321;
  - the date, row count and total seconds.

  NER output changes with any of these, so the file is useless without them.
- **Think is always passed explicitly** (`True` or `False`, never `None`), so Ollama's default for gemma4
  never decides it. Cap the reply length (Ollama's `num_predict` option), so that a model that keeps
  thinking cannot stall a worker. Count the rows that hit the cap.
- **Resume.** At start, read the ids already in the file and skip them. A killed job loses only the
  calls in flight. This matters on `gpu_short` (10 h cap) if think mode is slow.
- **Threads.** A `ThreadPool` with `imap_unordered`, writing from the main thread, needs no lock. Set
  `OLLAMA_NUM_PARALLEL` on the gemma4 server to at least the thread count, or the extra threads just
  queue.
- **Server address.** `ChatOllama` always calls `http://localhost:11434`. It does not read
  `OLLAMA_HOST`, and `LLMNERModel` passes no address through, so the tunnel must end on local port
  11434 of the machine running `run_ner`. For another port, add a `base_url` argument to the copied
  `LLMNERModel` and pass it on to `init_langchain_model`, which already forwards extra arguments to
  `ChatOllama`.
- **Failures.** `extract()` turns a reply it cannot parse into an empty list, but a connection error
  raises: `client.invoke` sits outside its `try`. Catch errors per question, log them, and write no line,
  so the next run retries that question. An Ollama outage must not be written down as "no entities".

```python
# illustration only
done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
todo = [r for r in rows if r["id"] not in done]
with ThreadPool(cfg.ner.threads) as pool, out.open("a") as f:
    for line in pool.imap_unordered(ner_one, todo):     # ner_one returns None on error
        if line:
            f.write(json.dumps(line) + "\n"); f.flush()
```

Check after the run: line count equals the number of subset questions. Report the questions with no
mentions, and the replies without `named_entities`.

## 5. Step 2: `link`

**One entity list for both linkers**: `cache/entity_ids.csv` in its row order. Both linkers then rank
the same 520,646 entities. The 792 entities missing from the cache (0.15% of test golds) are out of
reach for both until the cache is rebuilt.

**Before linking**, drop mentions that are empty after cleaning, and keep the first of any duplicates
(NER order). ColBERT gets `mentions`; the dense linker gets the matching `surface`.

Both linkers have the same contract:

```python
def link(mentions: list[str], k: int) -> list[list[tuple[str, float]]]:
    """One list per mention, in mention order: (entity_id, score), best first."""
```

- **ColBERT** (GFM-RAG's linker, `colbert-ir/colbertv2.0` as in its `el_model` config):
  `ColbertELModel(model_name_or_path=..., root="cache")`, then `.index(id_names)` in `entity_ids.csv`
  order. The index is cached under `cache/pylate/` and reused while the name list is unchanged.
  - Its `__call__` returns each hit's index *string*, keyed by mention. Mapping strings back to IDs would
    be ambiguous for 0.3% of the pool.
  - Chosen fix (Freya, 2026-11-15), which keeps the shipped class unchanged: after `.index()`, set
    `el.entity_list = entity_ids`, so the same lookup returns IDs.

  Mark that line `shortcut: relies on ColbertELModel.entity_list, re-check if gfm-rag is updated`.
- **Dense** (Qwen3, from `encode.py`'s cache):
  - load `encode.load_encoder()` and `cache/entity_embeddings.npy`;
  - encode the mentions with `encode_query(surface, normalize_embeddings=True)`;
  - score them against the matrix and take the top k with `np.argpartition` (or torch on the GPU).

  Its index text, model and prompt match T0 exactly. B1-dense against T0 therefore measures one thing:
  querying with NER mentions instead of the whole question.

The links file holds one line per question, with k = 50 candidates per mention:

```json
{"id": "17", "mentions": ["ted", "seth macfarlane"],
 "links": [[["yago:Ted__u0028_film_u0029_", 31.2], ...], [...]]}
```

It is kept apart from the rankings for two reasons:

- the merge rule can change without rerunning a linker;
- E0.5 needs per-mention lists to sort failures into "NER missed the span", "linked, but not first" and
  "linked first".

## 6. Step 3: `merge`

- **`round_robin`** (arm B1): round r takes the r-th candidate of each mention in turn, skips nodes
  already taken, and stops at 50. This is the rule for intents in protocol section 4.2 (rule 2), with
  mentions playing the part of intents. Write `intents` as the index of the mention that supplied each
  node, and the collapse diagnostic then works on B1 unchanged.
- **`top1`** (arm B1-top1): GFM-RAG's own setting (`topk=1`) is the first round only, so it is the
  first M nodes of the round-robin list, where M is the number of mentions that found anything.
- A question with no mentions gets `"nodes": []`. Report how many there are.

```python
# illustration only
def round_robin(links, budget):
    nodes, src = [], []
    for r in range(max(map(len, links), default=0)):
        for m, cands in enumerate(links):
            if r < len(cands) and cands[r][0] not in nodes and len(nodes) < budget:
                nodes.append(cands[r][0]); src.append(m)
    return nodes, src
```

## 7. Changes `evaluate.py` needs

1. **Empty lists.** `ranks["nodes"].explode()` turns `[]` into NaN, which fails the pool check. Use
   `.explode().dropna()`.
2. **Subset rows.** `validate_rankings` requires one line per question in the full split file, and B0
   ranks all of them. Running NER on all 40k validation questions is far more than E0.5 needs. A
   `subset: true` setting that keeps only the `subset` rows of the QA file fixes this. Trained arms
   will want the same setting (2k validation questions for selection).
3. **Set F1 for B1-top1.** F1@k is `2c / (k + n)`, so a list shorter than k scores below the F1 of the
   set it actually returned. Protocol section 5.1 asks for the set's own F1, `2c / (len(nodes) + n)`,
   next to F1@k, along with the mean list length (protocol section 4.2, rule 4).

## 8. Config, arms and build order

```yaml
# conf/arm/B1.yaml
# @package _global_
name: B1
ner:    {model: gemma4:12b, think: false, temperature: 0.0, num_predict: 512, threads: 8}
linker: {kind: colbert, model: colbert-ir/colbertv2.0}    # kind: dense uses encode.py's encoder
merge:  round_robin                                       # top1 = GFM-RAG as shipped
```

The `node` and `query` keys the file has now don't apply to B1. Drop them, so the resolved config
doesn't claim a fusion that B1 doesn't use. `num_predict: 512` is a guess; set it from the timing run.

Variants are command-line overrides, with a name so the ledger keeps them apart:
`arm=B1 merge=top1 name=B1-top1`, `arm=B1 linker.kind=dense name=B1-dense`,
`arm=B1 ner.think=true name=B1-think`. One NER file per think setting and one links file per linker are
shared by every variant that uses them.

| Arm | NER | Linker | Merge | Answers |
|---|---|---|---|---|
| B1-top1 | gemma4, think off | ColBERT, ID names | top1 | GFM-RAG as shipped |
| B1 | same | same | round-robin | status quo at the 50-node budget every arm uses |
| B1-dense | same | Qwen3 cache | round-robin | linker and index text; against T0, NER mentions vs the whole question |
| B1-think | think on | ColBERT | round-robin | what thinking changes, with traces to read |

**Build order**, each step with its check:

1. **`load_encoder()` in `encode.py`.** Re-encode 5 cached questions in `envs/seedrec` and in
   `envs/gfmrag`. Both should match their rows in `query_embeddings.npy` (cosine ≥ 0.999). If
   `envs/gfmrag` misses, run the dense linker in `envs/seedrec` instead; the NER file is the same either
   way.
2. **`run_ner` on 50 validation-subset questions, think off and on, through the tunnel.** Gives seconds
   per question, which scales up to 1,980 validation and 4,986 test questions. Read 10 replies and
   traces by eye.
3. **ColBERT index** over the 520,646 ID names, as a GPU job. Note the build time.
4. **`link` and `merge` on those 50.** Every node is in the pool, `intents` has the length of `nodes`,
   and the top1 list is a prefix of the round-robin list. For 5 questions, check by hand that each
   mention's first candidate is a sensible entity.
5. **Validation subset end to end**, then `evaluate.py`, then a ledger line. Then the test subset for
   E0.5.

## 9. Decisions

Freya, 2026-11-15:

- **B1 is the 50-node round-robin.** B1-top1 is a separate variant that matches GFM-RAG's own setting.
- **Think is off by default.** B1-think is the override `ner.think=true`.
- **B1 runs in `envs/gfmrag`, with GFM-RAG's PLAID index.** `evaluate.py` stays in `envs/seedrec`, and
  the rankings file connects the two. Sections 1–8 describe this setup.

**Considered and dropped (2026-11-15): one environment.** Putting B1 in `envs/seedrec` would mean giving
up PLAID, for two reasons:

- PLAID's library, fast-plaid, has wheels only for torch 2.7–2.11, each pinned to an exact torch
  version.
- pylate 1.6.0 pins sentence-transformers 5.3.0 and transformers ≤ 5.3.0.

Installing pylate normally would move `envs/seedrec` from torch 2.13+cu129 to 2.11 and from CUDA 12.9
to 13, which breaks cuML. The way around it was to install pylate without fast-plaid and score every
name exactly. Freya ruled that out because of the latency of exact search.

- **ColBERT ID mapping uses the `entity_list` swap** (section 5), so the shipped class stays unchanged.
  It is safe because GFM-RAG's linker files match commit b3e4321 in content. Section 8 step 4 catches a
  broken mapping on the first 50 questions.

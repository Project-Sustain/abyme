# Abyme
This codebase is for Abyme, a research project intended to improve entity-linking for KG-RAG by encoding entities and queries as points on a hypersphere, constrained by nested transitive boxes over each entity's ontological classes.

In highly structured knowledge base (domain sciences, YAGO, Wikidata, etc.), data is bifurcated into a class-level hypergraph and an instance-level entity graph. The class-level hypergraph defines a hierarchal ontology of classes, which define "is-a" subclass relations. While prior work has explored nested Euclidean box representations based on ontology types (Concept2Box/Query2Box) and unstructured relationship-dictated boxes on a hypersphere (Polar Ducks And Where to Find Them) for knowledge graph completion and entity-mention linking respectively, no work has explored leveraging nested class boxes on a hypersphere for entity alignment and disambiguation in the context of KG-RAG. Much of this work takes inspiration from Meta's BLINK and DUCK projects, which uses biencoders for entity mention disambiguation (https://github.com/facebookresearch/BLINK).

## Research Questions
Our research questions are as follows:
1. Multi-intent entity linking for scientific KGs. We formulate en-
tity linking as a task in which the appropriate granularity
depends on the user’s intent. We introduce a granularity-
tolerant score that gives partial credit for a correct ancestor,
with greater credit for ancestors closer to the target.
2. Hierarchy-aware serialization (RQ1). We serialize an
entity’s ancestor path and local neighborhood and supply
structural position encodings that distinguish a token’s place
in the graph from its place in the sequence
3. Nested polar boxes from hierarchical relations (RQ2).
We extend flat relation boxes to nested concept boxes
through objectives for containment, disjointness, and depth
calibration. The linker retains the learned geometry at infer-
ence, when it must choose among candidates (Section 4.2).
4. Multi-intent single embeddings (RQ3). We use light-
weight intent heads with one stored vector per entity to serve
descriptive, proximity, structural, and hierarchical queries.
We examine the storage cost of this representation and the
interference among intents
5. Evaluation across scientific and general KGs (RQ1–
RQ3). Our evaluation spans scientific KGs [TODO: ORKG,
OpenAlex concepts, MeSH, GO] and general-domain
Wikidata/YAGO graphs. It examines linking accuracy, sib-
ling disambiguation, hierarchy reconstruction, and retrieval
across intents.

## Tasks
1. Data preprocessing and indexing:
    - Query datasets will be stored in the `./data/datasets` directory. Each KGQA dataset will have natural language queries and gold entities (correct links) over a given knowledge graph. Knowledge graphs define both the entity-level links and the underlying ontology. Datasets will likely be stored in different formats, which we need to standardize and make easy to integrate into a training loop. The KG entities should be easily indexible for random sampling and contrastive scoring. Similarly, queries should be easy to shuffle and batch for minibatch training. 
    - Hierarchy-aware serialization: We should define each entity's hierarchal serialization at indexing time. This should be something we can swap out based on what an experiment arm dictates. We define an example serialization sequence as: `x_e = [CLS] name(e) [SEP] D(e) [PATH] a_k->...->a_1 [NBR] (r_1, n_1)...(r_m, n_m)`, where a_k->...->a_1 is a sampled ancestor path in the ontology hierarchy and (r_j, n_j) are sampled non-hierarchal neighbors in the entity-level graph. To restore the structure lost by linearization, each token receives, in addition to its sequential position, a structural position encoding consisting of (a) its segment type, (b) its depth in 𝐻 relative to e, and (c) a branch identifier for multiple parents in the DAG. [TODO: Specify sampling of paths when 𝐻 is a DAG with many parents; truncation policy; ablate (a)–(c).]
        - Start with serialized L-hop Random Walk to represent local structure
            - Use a node2vec style random walk with return parameter p mapping onto traversing down the tree from parent->child, and the in-out parameter q mapping onto traversing up the tree from child->parent; experiment with different values of p, q
            - On truncation: Hard cutoff of walk budget L or reaching the root of a tree within the polyhierarchy?
    - We will start by using the YAGO 4.5 KG and Dynamic KGQA datasets stored locally, and expand to scientific KGs later on
2. Model Design
    - Need to map x_e ∈ R^𝑑 to spherical coordinates  𝜙𝑒 ∈ [0, 𝜋]^(𝑑 −1) (the last angle restricted to [0, 𝜋] so that a box cannot wrap around the sphere)
    - Each concept 𝑐 ∈ E_ℎ has a box Box(𝑐) = [l_𝑐 , u_𝑐 ] in angle space, open in the radial direction so that the norm ∥z𝑒 ∥ remains free to encode popularity or specificity. Boxes are computed from the concept's own encoding, so a concept is simultaneously a point (as an entity) and a region (as a category): `𝑐 = 𝜋 𝜎 (𝑊𝑙 * z𝑐), u𝑐 = l𝑐 + (𝜋 − l𝑐 ) ⊙ 𝜎 (𝑊𝑢 * z𝑐) + 𝛿_min` [TODO: Ensure u𝑐 <= 𝜋, choose clipping or reparameterization]
    - Point-in-box distance: Use inside/outside box distance. Use the inside/outside distance, dist(e, c) = ∥·∥ of the scaled offset from the box center when 𝜙𝑒 ∈ Box(𝑐), and a penalty growing with the box width otherwise
    - Loss Objectives:
        - `L_in =∑︁(𝑒,𝑐): 𝑒 ⪯ 𝑐 [︁𝛾 + dist(𝑒, 𝑐) − dist(𝑒, 𝑐−)]︁_+` (membership)
        - `L_nest =∑︁(𝑐,𝑝): 𝑐 ≺ 𝑝 ∥[l𝑝 − l𝑐 ]_+∥_1 + ∥[u𝑐 − u𝑝 ]_+∥_1` (containment)
        - `L_disj =∑︁(𝑐,𝑐′) ∈ S Vol(︁Box(𝑐) ∩ Box(𝑐′))︁` (sibling disjointness)
        - `L_depth = ∑︁𝑐 (︁log Vol(Box(𝑐)) − 𝛽 depth(𝑐) − 𝑏)︁^2` (depth calibration)
        - c^- is a sampled non-ancestor (with hard negatives drawn from siblings and cousins), S is a set of sibling pairs that are known to be disjoint, and Vol is computed with a soft volume (Gumbel or softplus) to avoid vanishing gradients.  [TODO: Decide whether disjointness applies to all siblings or only to those marked disjoint; scientific taxonomies often overlap. Additionally, look into Polaris (in `../papers/`) for potential alternative encoding methods]
3. Multi-Intent Single Embeddings
    - We only store entity embeddings (z_e). Each intent i has a light head g_i (a linear map, or an orthogonal rotation followed by a coordinate mask) and a score:
        - 𝑠_desc (𝑞, 𝑒) = ⟨ℎ(𝑞), 𝑔desc (z𝑒 )⟩,
        - 𝑠_prox (𝑒, 𝑒′) = ⟨𝑔prox (z𝑒 ), 𝑔prox (z𝑒′ )⟩,
        - 𝑠_struct (𝑒, 𝑒′) = ⟨𝑔struct (z𝑒 ), 𝑔struct (z𝑒′ )⟩,
        - 𝑠_hier (𝑒, 𝑐) = −dist(𝑒, 𝑐)
    - Descriptive head is trained with in-batch and hard-negative contrastive loss L_desc on (query, entity) pairs; the proximity head with random walk co-occurrence pairs L_prox; the structural head with pairs that share structural roles (e.g. matching relation-type signatures, in the spirit of duck typing) L_struct. To limit cross-intent confusion we add an interference penalty `L_orth =  ∑︁𝑖≠𝑗 ∥𝐺^⊤_𝑖 𝐺_𝑗∥^2_𝐹` on the head matrices.
    -  [TODO: Compare against: separate embeddings per intent (upper bound, |I|× storage) and Matryoshka-style nested dimensions.]
    - Total loss: `L = L_desc + 𝜆_in * L_in + 𝜆_nest * L_nest + 𝜆_disj L_disj+ 𝜆_depth L_depth + 𝜆_prox * L_prox + 𝜆_struct * L_struct + 𝜆_orth * L_orth`

4. Evaluation Tasks:
    - Entity Retrieval:  free-text queries written at different expertise levels (expert terms, lay paraphrases, acronyms) to entities; Recall@𝑘, MRR, nDCG@10. [TODO: Describe how lay queries are built, e.g., LLM paraphrases validated by annotators. Perhaps look into how STaRK handled KGQA query-generation from different "identities"?]
    -  Entity linking (RQ1, general KG): standard benchmarks used by [3, 46]; InKB micro-F1
    - Hierarchy reconstruction (RQ2): predict held-out subclass-of edges and transitive ancestors; F1, mean average precision; also evaluate by depth bucket and on unseen concepts.
    - Hierarchical navigation (RQ2): given a concept, retrieve its descendants or ancestors; precision/recall of box membership.
    - Multi-intent queries (RQ3): the same query entity evaluated under each intent; per-intent metric, cross-intent confusion rate, and bytes per entity.

5. Implementation Choices:
    - Backbone encoder: RoBERTa, SciBERT, Off-the-shelf single-vector embeddings in place of BERT [CLS] tokens?
    - 𝑑, 𝛿min, 𝛾, loss weights 
    - Negative mining schedule
    - Hardware: HPC cluster A100s, distributed training on RTX 4000 Ada Generations
    - Training time

5. Baselines:
    - Initialize baselines for:
        - Text: BM25, SciBERT, SPECTER, BLINK, DUCK
        - Graph/Geometric: TransE, node2vec, struc2vec, Poincare, BoxE, Query2Box
        - Multi-vector: separate per-intent encoders, Matryoshka

## Directory Structure
- `data/`: All of the datasets used in training and evaluation
- `scripts/`: Any build/processing/training scripts, including SLURM jobs
- `common/`: Any common functionalities that can be imported and referenced across modules
- `models/`: Any files related to model definitions
- `seedrec/`: First attempt at multiview representation, framed as a two-towers recommendation approach
- `polar_duck/`: DUCK replication

## Running experiments
Run from the repo root; any config value can be overridden on the command line:
```
python -m scripts.train model.lr=0.01 ontology=yago
```
Runs are written to `runs/<date>/<time>/` and logged to the wandb project `abyme`.

One-time wandb setup: create an account at https://wandb.ai, then run `wandb login` on a machine with internet. This stores the API key in `~/.netrc`.

SLURM nodes have no internet, so runs default to `wandb.mode=offline`. From the login node, upload them with `wandb sync` on the offline-run directories under `runs/` (the `wandb/offline-run-*` folders).

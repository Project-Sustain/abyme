# Data Sources
Our datasets are split into two corpora, Ontologies and Queries.

## Ontologies
All ontologies are assumed to be presented in RDF format. Ontologies should be placed in `abyme/data/ontologies/` for processing. 

- MeSH: An ontology of Medical Subject Headings. [Say something about the ontology structure] https://nlmpubs.nlm.nih.gov/projects/mesh/rdf/2025/, under `mesh2025.nt.gz`
- YAGO 4.5: An ontology of Wikidata entities. [Same as MeSH] https://yago-knowledge.org/data/yago4.5/, under yago-4.5.0.2.zip. Put the zip in `data/version_4.5/archive/`. Three files go in `data/version_4.5/data/`:
    - `yago-taxonomy.ttl` (from the zip): the class hierarchy, 166,360 subclass edges.
    - `yago-schema.ttl` (from the zip): disjointness and property shapes. Its 39 subclass edges are all in the taxonomy too.
    - `yago-class-text.ttl`: English names, alternate names and descriptions of the classes. Build it from the zip with `bash scripts/yago_text.sh` (~10 minutes, 37MB; the zip is streamed, not unpacked).
    - NOTE: The entire dataset zip is massive (12GB compressed, ~150GB uncompressed). To save disk space, you can alternatively download just these three files from here: **TODO:** Insert Google Drive link here.
- AgroVoc: A unified ontology of agricultural concepts. https://data.apps.fao.org/catalog/dataset/agrovoc-release. Download the N-Triples version of the core dump, https://agrovoc.fao.org/latestAgrovoc/agrovoc_core.nt.zip (75MB), and unzip it to `agrovoc_core.nt` (1.1GB).
- UMLS: TODO
- SNOMED: TODO. Possible RDF source, not checked yet: https://bioportal.bioontology.org/ontologies/SNOMEDCT?p=summary

## Queries
All queries are assumed to come from HuggingFace Datasets, and do not need to be pre-downloaded. COMETA is the exception, see below.

- BigBIO Datasets: The following datasets are loaded via the `BigBIO` dataset collection on HuggingFace: https://huggingface.co/bigbio. All datasets are loaded using the [Knowledge Base schema template](https://github.com/bigscience-workshop/biomedical/blob/main/task_schemas.md)
    - BC5CDR: A collection of 1500 PubMed articles annotated with mentions of chemicals, diseases, and chemical-induced disease interactions mapped to their corresponding MeSH identifiers.
    - AskAPatient: A collection of posts from AskAPatient containing informal text mentions of formal medical concepts across SNOMED and the Australian Medicines Terminology (AMT). NOTE: Each entry is only the mention, with no surrounding text, and the splits are 10 folds (`train_0` to `test_9`).
- KILT Datasets (Entity Linking Subset): A collection of open-domain entity linking datasets included in Meta's KILT collection. KILT took each dataset and annotated each text chunk containing an entity mention, with an associated Wikipedia entity title and page ID for each. A relatively standard set of benchmarks for Entity Disambiguation models. These can be fetched via the HuggingFace page: https://huggingface.co/datasets/facebook/kilt_tasks, under the `aidayago2`, `wned`, and `cweb` splits:
    - AIDA-CoNLL: Named-entity mentions from the CoNLL 2003 Reuters news corpus, mapped to YAGO 2 entities
    - WNED-WIKI: 6821 mentions of 320 Wikipedia articles
    - WNED-CWEB: 320 sampled web documents from the ClueWeb12 corpus with 11,154 entity mentions, linked Wikipedia articles
    - **TODO:** We're currently targeting mention-concept linking in the ontology graph. All of these datasets target entity-level mentions. How do we want to handle this?
- COMETA: A collection of Reddit posts mentioning SNOMED concepts, collected from 68 health-themed subreddits. Meant to test medical entity-linking on informal language and zero-shot concepts. NOTE: Not publicly available from BigBIO on HuggingFace. We have the original CSV splits in `data/QA/cometa/splits/`, which need their own loader (**TODO**).


## How To Use
Once the necessary ontologies are downloaded, the following pipeline will put these datasets into the correct format for training and evaluation. Run the commands from the repo root. Files are read from and written to `data_root` in `configs/train.yaml`, which the `ABYME_DATA` environment variable overrides.

### Queries
- `python -m data.load_datasets <dataset_name>`: Fetches a BigBIO dataset's splits (e.g. `bc5cdr`, `ask_a_patient`) from HuggingFace and saves them as parquet files under `data/QA/<dataset_name>/splits`, stored in their original format. This runs the loader script from that BigBIO repo.
    - BigBIO Format: `|id|document_id|passages|entities|events|coreferences|relations|`
    - KILT Format: `|id|input|meta|output|`. **TODO:** Not supported yet, on hold until we settle the question in the Queries section.
- `queries.py load_bigbio_kb`: Takes in a `BigBIO` parquet split produced by `load_datasets.py` and a gold map, unpacks each row into (mention, context, concept_id)
- `queries.py load_kilt`: **TODO:** On hold, same question.

### Ontologies
`python -m data.ontology <step> <ontology>`, e.g. `python -m data.ontology load_hierarchy mesh`. Each step is also a function that takes `(ontology_config, data_root)`. Each step builds whatever it needs first. Artifacts are stored under `data/cache/<ontology>` and rebuilt when a source file or the config changes.

| Step | Gives | For |
|---|---|---|
| `triples` | Every statement: `src, dest, relation_type` | everything below |
| `load_hierarchy` | [2, E] list of (child_id, parent_id), and the concepts: `id, iri` | boxes, Poincare |
| `load_graph` | [3, E] list of (src_id, dest_id, relation_id) over every edge that isn't a literal, and the node and relation ids. Parents the hierarchy derives rather than reads are added as the relation `derived_parent`. Concepts keep their `load_hierarchy` ids | TransE, node2vec, BoxE |
| `load_lookup` | One row per concept: `id, iri, db_id, name, synonyms, definition` | looking concepts up |
| `load_gold_map` | `db_id, concept_id`: the gold ids in the queries to our concept ids | `load_bigbio_kb` |
| `load_concept_text` | One row per gold id: `db_id, name, synonyms, definition, concept_ids` | BM25, SciBERT, SPECTER, BLINK |

### Adding an ontology
Add `configs/ontology/<name>.yaml` with its source files, prefixes, hierarchy predicates, and the paths to its names, synonyms and definitions; `agrovoc.yaml` is a small example. If its concepts or edges need rules of their own, point `adapter` at a module that defines `edges` and `records`, as `mesh.yaml` does with `data/mesh.py`.

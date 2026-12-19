# Duck replication: input sources (pinned 2026-12-03, HEAD + range reads only, nothing downloaded in full)

All sizes are `Content-Length` from HEAD requests. `fetch.sh` (same dir) downloads into `data/duck/raw/<subdir>`.

| # | Item | URL | Size | Format / key fields | Verified |
|---|------|-----|------|---------------------|----------|
| 1a | BLINK train (KILT fmt) | https://dl.fbaipublicfiles.com/KILT/blink-train-kilt.jsonl | 11.41 GB | jsonl, 9M lines; `input`, `meta.{left_context,mention,right_context}`, `output[0].provenance[0].{wikipedia_id,title}` | y (first 2 records), line count from KILT README |
| 1b | BLINK dev (KILT fmt) | .../KILT/blink-dev-kilt.jsonl | 12.6 MB | same, 10,000 lines | y |
| 2 | KILT knowledge source | .../KILT/kilt_knowledgesource.json | 37.32 GB | jsonl, 5,903,530 pages; `wikipedia_id`, `wikipedia_title`, `text` (list), `anchors`, `categories`, `history`, `wikidata_info.wikidata_id` | y (first 79 records) |
| 3a | GENRE ED test sets | http://dl.fbaipublicfiles.com/GENRE/{aida,msnbc,aquaint,ace2004,clueweb,wiki}-test-kilt.jsonl | 14.2 / 2.0 / 2.1 / 0.87 / 38.8 / 19.5 MB | jsonl; KILT fields + `candidates` (list of Wikipedia titles); gold = `output[0].provenance[0].title` (no id) | y (first ~900 lines of 4 of 6) |
| 3b | GENRE AIDA train / dev | .../GENRE/aida-train-kilt.jsonl, aida-dev-kilt.jsonl | 58.2 / 15.3 MB | same, with `candidates` (train: 100 on the first record) | y (train first record) |
| 4 | Pershina et al. 2015 AIDA candidates | https://github.com/masha-p/PPRforNED (`AIDA_candidates/`) | ~104 MB, 1393 files | one file per AIDA doc; `ENTITY` + `CANDIDATE` lines, tab-separated `key:value` | y (readme + 1 file) |
| 5 | ReFinED p(e\|m) | https://s3.amazonaws.com/refined.public/2022_oct/wikipedia_data/pem.lmdb | 1.42 GB (Wikidata-set variant: 3.85 GB) | LMDB single file; key = normalised surface form, value = JSON list of (QID, prob) | partly (HEAD, LMDB magic bytes; contents not opened) |
| 6 | Wikidata JSON dump | https://dumps.wikimedia.your.org/wikidatawiki/entities/20261130/wikidata-20261130-all.json.gz | 157.55 GB | gzip, one entity per line inside a JSON array | y (size, sha1 file, speed) |
| 7 | GENRE title->QID map | .../GENRE/lang_title2wikidataID-normalized_with_redirect.pkl | 3.88 GB | pickle: (lang, title) -> set of QIDs, 105 languages | size only |
| 8 | RoBERTa-large | HF `FacebookAI/roberta-large`, `model.safetensors` | 1.42 GB | safetensors, MIT | y (file list) |

Totals: default `all` (small + kilt + blink + wikidata + model) = about 208 GB (0.3 + 37.3 + 11.4 + 157.6 + 1.4). `extras` (ReFinED pem + GENRE title map) = +5.3 GB, not in `all`. The Wikidata dump stays as 4 part files `$RAW/wikidata/wikidata-20261130-all.json.gz.part{0..3}` (no concatenation, no extra disk) and is consumed as `cat $RAW/wikidata/<F>.part{0..3} | pigz -dc` (pigz at /bin/pigz).

## 1. BLINK train/dev
Lives under `KILT/` (the `GENRE/` and `BLINK/` paths for these names return 403). Sample (trimmed):
```
{"id":"blink-train-0","input":"... Shueisha's \" [START_ENT] Weekly Young Jump [END_ENT] \" magazine on ...",
 "output":[{"answer":"Weekly Young Jump","provenance":[{"wikipedia_id":"1845521","title":"Weekly Young Jump"}]}],
 "meta":{"mention":"Weekly Young Jump","left_context":"A one-shot manga ... Shueisha's \"","right_context":"\" magazine on August 4, 2011 ..."}}
```
Use `meta.left_context/mention/right_context` (contexts are already stripped of markers; `input` is the same text with markers). `wikipedia_id` is a string and is the join key to KILT. `output.answer` can differ in dash/case from the mention text (dev example: mention "Battle of Jena-Auerstadt" -> title "Battle of Jena–Auerstedt"). Train ids `blink-train-N`.

## 2. KILT knowledge source
Record (text trimmed): `{"_id":"290","wikipedia_id":"290","wikipedia_title":"A","text":["A\n","A (named , plural ...) is the first letter ...\n", ...],"anchors":[{"text","href","paragraph_id","start","end","wikipedia_title","wikipedia_id"}...],"categories":"ISO basic Latin letters","history":{"revid":907008348,"timestamp":"2019-07-19T...","url":...},"wikidata_info":{"wikidata_id":"Q9659"}}`.
- `text[0]` is the title plus newline (79 of 79 sampled), paragraphs follow; section headers appear as `Section::::Name.` paragraphs (KILT convention, not seen in sample).
- `wikidata_info.wikidata_id` was present in 79 of 79 sampled records. Coverage over all 5.9M pages is NOT verified; count it in the T-prep entity script. Some records carry only `wikidata_id`, others also label/description/aliases.
- Snapshot is Wikipedia 2019-08-01 (`history.timestamp` of 2019-07). License: KILT MIT; text is Wikipedia CC BY-SA.

## 3. ED test sets and candidate sets
GENRE's `download_all_datasets.sh` is the source of the test files. Each record carries its own candidate list, so **GENRE's evaluation script reads candidates from `doc["candidates"]`** (`evaluate_kilt_dataset.py --candidates`); without that flag it decodes over the whole KILT trie. No separate dict or pickle exists. Sample (trimmed):
```
{"id":"0","input":"Soccer [START_ENT] Japan [END_ENT] Get Lucky Win China ...",
 "output":[{"answer":"Japan national football team","provenance":[{"title":"Japan national football team"}]}],
 "meta":{"left_context":"Soccer","mention":"Japan","right_context":"Get Lucky Win China ..."},
 "candidates":["Japan","Japan national football team","Empire of Japan","Japan (band)", ...]}
```
Measured on the first ~900 lines of each file: candidates per mention are 0-100 (cap 100), mean 53 (AIDA), 44 (CWEB), 53 (WIKI), 48 (ACE2004); gold is inside the candidate list for 99.9% (AIDA), 95.0% (CWEB), 88.2% (WIKI), 92.2% (ACE2004) of sampled mentions. Those recall values are the ceiling of this candidate source (the later lines may differ). Candidate order is the source order (probably p(e|m) descending; not verified).
The candidates are Wikipedia **titles** (KILT 2019 naming); gold is a title, not a wikipedia_id. Duck's "same candidate sets as De Cao 2021 / Le & Titov 2019" is exactly this field.

**Recommendation: use the `candidates` field of the GENRE `*-test-kilt.jsonl` / `aida-{train,dev}-kilt.jsonl` files.** Join recipe: build `title -> wikipedia_id` from KILT `wikipedia_title` (exact match, case-sensitive; GENRE built these against the KILT 2019-08 titles, but redirect handling in the files is an assumption, not verified), map `gold` and every candidate through it, drop (and count) titles that do not resolve, keep order. Log the unresolved rate per dataset; I could not verify it without the 35 GB KILT file. If it is non-trivial, fall back to a title match after `_`->space and first-letter normalisation, then to the optional title map (item 7). The GENRE test `id` is the running index within the file; AIDA documents are not labelled in it.
The six sets are InKB only (GENRE files); mention counts were not checked (expected about 4.5k AIDA testb).
License: GENRE data/code CC-BY-NC 4.0. AIDA-CoNLL text derives from Reuters (research licence); not our concern for local replication.

## 4. Pershina et al. (2015) AIDA candidates
Repo `masha-p/PPRforNED` (no license file; last push 2017). Files `AIDA_candidates/PART_1_1000/<N>` and `PART_1001_1393/<N>`, N = AIDA-CoNLL doc number (1393 docs = train 946 + testa 216 + testb 231, testb being N = 1163..1393 per the usual AIDA order; unverified). Sample:
```
ENTITY	text:Romania	normalName:romania	predictedType:UNK	q:true	qid:Q1002	docId:1002	origText:Romania	url:http://en.wikipedia.org/wiki/Romania
CANDIDATE	id:25445	inCount:52892	outCount:1099	links:979061;...	url:http://en.wikipedia.org/wiki/Romania	name:Romania	normalName:romania	normalWikiTitle:romania	predictedType:GPE
```
- One `ENTITY` line per AIDA mention (gold in `url:`, `url:NIL` when out of KB), followed by its `CANDIDATE` lines; the gold candidate, if present, is listed FIRST (shuffle before use). `qid:Q1002` is the query id, NOT a Wikidata id.
- Candidates are keyed by Wikipedia page id (`id:`, circa 2013 dump) and by title in `url:`/`name:` (URL-encoded with underscores). Join to KILT by decoded title -> wikipedia_title (fallback to page id equality); unmatched ones are dropped and counted.
- Mapping ENTITY lines to the GENRE AIDA mentions: by doc number and mention order (text equality as a check). Not verified; a mention-text mismatch rate should be logged.
- Size: 1393 small files, about 104 MB total.

## 5. ReFinED priors
`resources_constants.py`: bucket `refined.public`, prefix `2022_oct/`. Publicly readable without credentials (boto3 uses unsigned requests). Use path-style HTTPS (`https://s3.amazonaws.com/refined.public/...`); the virtual-host form fails TLS because the bucket name has a dot. Files:
- `wikipedia_data/pem.lmdb` 1,420,353,536 B (entity set = Wikipedia pages, about 6M; last-modified 2022-11-23). `wikidata_data/pem.lmdb` 3,847,045,120 B (all Wikidata, about 33M).
- LMDB opened with `subdir=False`; keys are UTF-8 normalised surface forms (`normalize_surface_form`: lowercase, drop leading "the ", unidecode, remove `.` `"` `'s` `'` backtick); value is JSON `[[qid, p], ...]` sorted by p descending (no cap in the Wikipedia build I could confirm; code comment mentions 30 to save space).
- The pem mixes hyperlink counts, page titles, redirects, Wikidata labels/aliases and the AIDA `aida_means` table (so it contains AIDA-specific alias information) and its values are QIDs, so converting to wikipedia_ids needs KILT `wikidata_info`. Apache-2.0 code; the data license is not stated.
- Needs the `lmdb` python package, which is NOT installed in `seedrec-cu130`. Contents were not opened (only HEAD, LMDB magic bytes `0xBEEFC0DE`).
- It is practical to download (1.4 GB) but not a drop-in: the contract's `priors.parquet` (top-3 wikipedia_ids per normalised mention) is easier to compute from BLINK's own 9M pairs and avoids the AIDA-means leak. I put pem in `extras` for comparison; I recommend the BLINK-computed priors as the primary source.

## 6. Wikidata dump
- Current: `wikidata-20261130-all.json.gz`, 157,553,147,876 B, finished 2026-12-02 05:01 UTC (it is what `latest-all.json.gz` points to today). A newer dated directory `20261202` exists but holds only lexemes so far. Also `.bz2` 104,191,333,713 B (34% smaller to download but far slower to decompress; gz recommended).
- Checksums: https://dumps.wikimedia.org/wikidatawiki/entities/20261130/wikidata-20261130-sha1sums.txt (gz sha1 `47f82e1da196792e8a140392028317301ec962a6`) and `...-md5sums.txt` (`228d888071a86eea09e0c861f553cb51`).
- Pin the dated URL, not `latest-all` (latest moves weekly).
- Measured 50 MB range reads from this host: dumps.wikimedia.org 3.46 MB/s; dumps.wikimedia.your.org 4.90 MB/s single stream, and 4 parallel streams on your.org each held ~3.0-3.1 MB/s (about 12 MB/s total; 157.6 GB is about 3.6 h). your.org serves the identical size and Last-Modified. `ftp.acc.umu.se` (UMU): the 20261130 directory is empty there (no `all.json`), so unusable now. Scatter, C3SL and the aerotechnet mirror: not usable/not probed successfully (scatter paths 404). The primary throttles parallel connections, which is why `fetch.sh` uses your.org with 4 range streams.
- Not tested: whether more than 4 streams scale, or real throughput over a full-length transfer.

## 7. GENRE title -> Wikidata map
`https://dl.fbaipublicfiles.com/GENRE/lang_title2wikidataID-normalized_with_redirect.pkl`, 3,881,415,585 B (inverse `wikidataID2lang_title-...pkl` also exists). Key format `(lang, title)` -> set of QIDs per the mGENRE README (`tuple(reversed("title >> lang".split(" >> ")))`, i.e. `("en", title)`); contents not inspected. Only needed as a cross-check against KILT `wikidata_info` (in `extras`). Pickle: load only under `python -I`, in a throwaway process.

## 8. RoBERTa-large
HF `FacebookAI/roberta-large` (revision sha 722cf37b..., MIT). Fetch `model.safetensors` (1,421,700,479 B). `pytorch_model.bin` is 1.43 GB, `flax`/`tf`/`onnx` are not needed. Tokenizer/config are already in the cache; `fetch.sh model` uses `allow_patterns=['model.safetensors']`.

## Not verified
- KILT `wikidata_id` coverage over all 5.9M pages; fraction of GENRE-file titles that resolve in KILT; exact mention counts per ED set.
- Candidate order semantics, and recall values beyond the sampled head of each file (ACE2004 sampled 257 mentions, MSNBC and AQUAINT candidate stats not sampled).
- AIDA doc numbering for the Pershina join.
- ReFinED pem contents and the data license.

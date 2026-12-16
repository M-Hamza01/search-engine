# Search Engine — Indexing, Barrels, Ranked Search and Web App

This repository contains the CS-250 Data Structures and Algorithms search engine project: indexing (Stage 2), barrels (Stage 3), ranked and semantic search (Stage 4) and the web app (Stage 5). It transforms arXiv metadata into the core structures required by the search engine:

- a lexicon that assigns a stable integer ID to every term;
- a forward index that records the terms present in each document;
- an inverted index that provides efficient term-to-document lookup;
- barrels that split the inverted index into small files, so a query only loads what it needs; and
- ranked (BM25F) and semantic (GloVe query expansion) search over the index.

The implementation uses Python's standard library only. Indexes are stored as plain JSONL and binary-offset files; no database or external indexing framework is used.

## Team

| Member | Student ID | Primary responsibility |
|---|---:|---|
| Muhammad Hamza | 553436 | Build pipeline, configuration, dataset preparation, and documentation |
| Muhammad Rayyan Bilal | 545830 | Tokenization, corpus processing, lexicon, and forward index |
| Muhammad Asfand Khan | 554959 | Inverted index, lookup utilities, and validation tests |

Section: SE16-B

Course: CS-250 Data Structures and Algorithms

## Stage 2 deliverables

The project currently provides:

- deterministic tokenization and normalization;
- dense, stable word IDs in order of first occurrence;
- per-field term frequencies for title, authors, abstract, and categories;
- the first position of each term in the abstract;
- streamed forward-index construction;
- memory-bounded inverted-index construction using external sort-merge;
- random access to documents and posting lists through binary offset tables;
- handling and reporting of malformed, invalid, and duplicate records;
- command-line utilities for building and inspecting an index; and
- 69 automated tests covering individual components and end-to-end consistency.

## Repository structure

```text
frontend/                  Stage 5: React web app (deployed to Vercel)
render.yaml                Render Blueprint for the API
data/
  sample_arxiv.jsonl       Reproducible 402-document test corpus
indexer/
  barrels.py               Stage 3: barrel builder, BarrelReader and verifier
  build_index.py           Index construction command-line entry point
  config.py                File names and indexing defaults
  corpus.py                Corpus validation and random-access document store
  forward_index.py         Document analysis and forward-index writer
  inverted_index.py        External sort-merge and posting-list reader
  lexicon.py               Term-to-ID and ID-to-term mappings
  lookup.py                Index inspection command-line utility
  embeddings.py            Stage 4: GloVe word vectors and nearest-neighbour search
  search.py                Stage 4: BM25F ranked and semantic search
  engine.py                Stage 5: query engine behind the web app (filters, paging, uploads)
  server.py                Stage 5: JSON HTTP API for the web app
  tokenizer.py             Text and category tokenization
tests/
  test_indexing.py         Stage 2 unit and integration tests
  test_barrels.py          Stage 3 barrel tests
  test_search.py           Stage 4 ranking and semantic search tests
  test_engine.py           Stage 5 engine and HTTP API tests
tools/
  benchmark_barrels.py     Lookup time: monolithic index vs barrels
  make_sample_data.py      Deterministic sample-corpus generator
  make_subset.py           Evenly sampled 75,000-document corpus generator
```

## Requirements

- Python 3.9 or later
- No third-party Python packages

Commands below should be run from the repository root. On systems where `python` is not the Python 3 command, use `python3` or the appropriate Python launcher.

## Quick reproducible demonstration

The repository includes `data/sample_arxiv.jsonl`, containing two real arXiv records and 400 deterministically generated records. It allows the complete pipeline and test suite to run without downloading the full dataset.

Build a sample index:

```bash
python -m indexer.build_index --input data/sample_arxiv.jsonl --out index_data_sample
```

Inspect a posting list and perform an AND query:

```bash
python -m indexer.lookup --index-dir index_data_sample --word coisotropic
python -m indexer.lookup --index-dir index_data_sample --and voting election preference
python -m indexer.search --index-dir index_data_sample coisotropic poisson
```

Run the complete automated test suite:

```bash
python -m unittest discover -s tests -v
```

Expected result:

```text
Ran 69 tests
OK
```

## Full 75,000-document build

The evaluation corpus is derived from the [Cornell University arXiv metadata dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv), distributed under CC0 1.0. The repository includes the [75,000-record evaluation corpus](data/arxiv_subset_75k.jsonl). The original download is excluded from Git.

After downloading `arxiv-metadata-oai-snapshot.json`, create a subset evenly distributed across the source file:

```bash
python tools/make_subset.py --input arxiv-metadata-oai-snapshot.json --output data/arxiv_subset_75k.jsonl --count 75000
```

Build the complete index (lexicon, forward index, inverted index and barrels):

```bash
python -m indexer.build_index --input data/arxiv_subset_75k.jsonl --out index_data
```

The `--limit` option can restrict a build to the first N valid documents, `--batch-docs` controls the number of documents inverted in each in-memory batch, and `--barrel-mb` sets the barrel size (`0` skips barrels).

## Index representation

The build produces the following files:

| File | Purpose |
|---|---|
| `lexicon.json` | Maps each normalized term to a dense word ID |
| `forward_index.jsonl` | Stores the word IDs and field statistics for every document |
| `inverted_index.jsonl` | Stores a sorted posting list for every word ID |
| `inverted.offsets.bin` | Stores a 64-bit byte offset for each posting list |
| `barrels/` | Stage 3 barrel files, their offset tables and `barrels.json` |
| `docs.jsonl` | Stores searchable document metadata and text |
| `docs.offsets.bin` | Stores a 64-bit byte offset for each document |
| `doc_lengths.bin` | Stores the 32-bit token count of each document (BM25 length normalization) |
| `semantic_vocab.bin`, `semantic_vectors.bin` | GloVe vectors of lexicon words (only with `--glove`) |
| `build_stats.json` | Records corpus counts, skipped records, timings, and output sizes |

Each forward-index entry has the form:

```text
[word_id, tf_title, tf_authors, tf_abstract, tf_categories, first_abstract_position]
```

Each inverted posting adds the document ID at the beginning:

```text
[doc_id, tf_title, tf_authors, tf_abstract, tf_categories, first_abstract_position]
```

These statistics support later ranking requirements, including field weighting, early-term-position weighting, and recency scoring.

## Algorithms and data structures

### Tokenization

General text is converted to lowercase, Unicode accents are folded, and tokens are extracted as runs of ASCII letters and digits. One-character tokens and tokens longer than 40 characters are discarded. Stop words are retained because queries may require exact conjunctions containing words such as “and.” Categories use a separate tokenizer so identifiers such as `cs.GT` remain searchable as `cs.gt`.

### Lexicon

The lexicon maintains both a hash map from term to word ID and an array from word ID to term. Average lookup and insertion are O(1). IDs are dense and stable: adding a new term never changes an existing term's ID.

### Forward index

Documents are analyzed one at a time. Their forward-index entries and document records are written directly to disk, avoiding the need to retain the complete corpus in memory.

### Inverted index

The inverted index is constructed with a memory-bounded external sort-merge process:

1. Forward-index entries are inverted in configurable document batches.
2. Each batch is written as a run sorted by word ID.
3. Runs are combined with a heap-based k-way merge.
4. Posting lists remain sorted by document ID.

For P postings and R sorted runs, the merge requires O(P log R) time. Memory usage depends primarily on the selected batch size rather than the total corpus size.

### Random access

Binary offset tables map a word ID or document ID to its byte position in the corresponding JSONL file. This allows one seek and one line read instead of scanning or loading the entire index.

## Barrels (Stage 3)

The inverted index is split into **barrels** so a query only reads the small files it needs.
Barrel *b* holds the posting lists of word IDs in `[starts[b], starts[b+1])`; the barrel of a
word is found by binary search, O(log B). A barrel is closed once it reaches a target size
(8 MB by default), so barrels are about equal in size even though common words have long lists.

Files in `index_data/barrels/`: `barrels.json` (start ID of every barrel), and for each barrel
`barrel_NNNN.jsonl` (posting lines) plus `barrel_NNNN.offsets.bin` (offset of each word's line).
The posting lines use the Stage 2 JSONL format. `BarrelReader` uses the local offsets to seek to a posting list.

- **Build:** one streaming pass over `inverted_index.jsonl`, run automatically as pass 3 of
  `build_index` (`--barrel-mb N` sets the size, `--barrel-mb 0` skips it). O(P) time, memory for one barrel.
- **Read:** `BarrelReader` keeps at most 8 barrels open (LRU), caches recent posting lists,
  is thread-safe, and groups terms by barrel for multi-term queries.

```bash
python -m indexer.barrels build  --index-dir index_data --target-mb 8
python -m indexer.barrels info --index-dir index_data
python -m indexer.barrels get --index-dir index_data data structures
python -m indexer.barrels verify --index-dir index_data
python -m indexer.lookup --index-dir index_data --use-barrels --and data structures algorithms
python tools/benchmark_barrels.py --index-dir index_data
```

## Ranked search (Stage 4)

`indexer/search.py` ranks every document that contains at least one query word with **BM25F**.
For each query word, the per-field term frequencies stored in the posting are combined with field
weights (title 3, authors 2, abstract 1, categories 2) and then saturated and length-normalized:

```text
score += idf * tf' * (k1 + 1) / (tf' + k1 * (1 - b + b * doc_length / avg_doc_length))
idf    = ln(1 + (N - df + 0.5) / (df + 0.5)),   k1 = 1.2,  b = 0.75
```

Documents that contain more of the query words, rarer words, or words in the title therefore come
first. Posting lists are read through `BarrelReader`; document lengths come from `doc_lengths.bin`,
so scoring never touches `docs.jsonl`. The top *k* are selected with a heap in O(C log k) for C
candidates, and only those *k* documents are read from the document store.

```bash
python -m indexer.search --index-dir index_data dark matter halo
python -m indexer.search --index-dir index_data --top 20 quantum error correction
```

Example on the 75,000-document index:

```text
3956 matching documents for 'dark matter halo'
  1.  22.12  astro-ph/9708235   Microlensing implications for halo dark matter
  2.  21.95  1908.10858         Dark matter and no dark matter: On the halo mass of NGC 1052
  3.  21.93  astro-ph/9610249   The Flattened Dark Matter Halo of NGC 4244
```

Indexes built before Stage 4 have no `doc_lengths.bin`; rebuild them with `indexer.build_index`.

## Semantic search (Stage 4)

Exact-word search misses papers that use a different word for the same idea ("tumour" vs
"tumor", "car" vs "vehicle"). Semantic search expands the query with words that are close in
meaning according to pre-trained [GloVe](https://nlp.stanford.edu/projects/glove/) vectors
(Wikipedia + Gigaword, 400k words, 100 dimensions, Public Domain Dedication and License).

- **Build:** `indexer.embeddings` streams `glove.6B.100d.txt` straight out of the zip and keeps a
  unit-length vector for every lexicon word that appears in at least 3 documents and at most 20%
  of them (rarer words are mostly typos and LaTeX debris; more common ones carry no topic).
- **Query:** the vectors of the query words are averaged, so the expansion follows the whole query
  rather than each word alone. A brute-force cosine search over the kept vectors (one dot product
  per word, O(V·d)) returns up to 8 related words with similarity ≥ 0.6. Each is added to the BM25F
  query with weight 0.5 × similarity, so papers that use the exact query words still rank first and
  related papers follow. Results are cached per query.

GloVe is about 820 MB and is not stored in Git. Download it once into `embeddings/` (ignored by
Git) from [Stanford](https://nlp.stanford.edu/data/glove.6B.zip) or its official
[Hugging Face mirror](https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip), then:

```bash
python -m indexer.build_index --input data/arxiv_subset_75k.jsonl --out index_data --glove embeddings/glove.6B.zip
# or, for an index that is already built:
python -m indexer.embeddings --glove embeddings/glove.6B.zip --index-dir index_data
python -m indexer.search --index-dir index_data --semantic tumour growth
```

The repository also includes `data/glove_subset.txt.gz` (12.5 MB): only the 54,257 vectors the
75k index keeps, rounded to 4 decimals, in GloVe's text format. It gives the same neighbours as
the full file (similarities differ by at most 0.00005) and is what the deployed API uses, so
`--glove data/glove_subset.txt.gz` works without the download. It is regenerated with
`python tools/make_glove_subset.py --index-dir index_data` after a build with the full GloVe file.

Example on the 75,000-document index. The exact query only finds the British spelling; semantic
search also brings in papers that write "tumor":

```text
$ python -m indexer.search --index-dir index_data --top 5 --semantic tumour detection
related words: tumor (0.40), tumors (0.34), malignant (0.33), prostate (0.33), diagnosis (0.33), lesion (0.32), brain (0.32), melanoma (0.32)
5019 matching documents for 'tumour detection'
  1.  21.35  2608.17254         Heterogeneity-Aware Deep Learning for Tumour Classification from Multiparametric
  2.  21.07  2609.02411         The Diagnosis a Reporter Leaves Unspoken: Surfacing Frozen Tumor Features for Br
  3.  17.87  2006.06249         Control of tumour growth distributions through kinetic methods
  4.  16.84  2112.14320         Brain Tumor Classification by Cascaded Multiscale Multitask Learning Framework B
  5.  15.69  1711.01468         Ensembles of Multiple Models and Architectures for Robust Brain Tumour Segmentat
```

**Limitations.** GloVe is trained on general text, so it knows everyday meanings rather than
scientific ones: "dark matter" expands to "light", "bright", and "learning" to "teaching".
Because those words get at most half weight, the top results stay relevant, but recall gains
are largest for spelling variants and plain-language queries. The nearest-neighbour search is
pure Python and takes about 0.3 s per query, compared with 20–45 ms for exact search.


## Web app (Stage 5)

`frontend/` is the UniSearch React + Vite + Tailwind web app. It holds no data: every search,
document, suggestion and upload goes through the JSON API in `indexer/server.py`
(standard library only), which uses the query engine in `indexer/engine.py` (BM25 with field
weights, early-position and recency bonuses, filters, paging, suggestions and runtime uploads).

Run locally (Python 3.9+, Node.js 22, pnpm):

```bash
python -m indexer.server --index-dir index_data     # http://127.0.0.1:8000 (builds the sample index if none is given)
cd frontend && pnpm install && pnpm dev              # http://localhost:5173, /api is proxied to the backend
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/search?q=&semantic=1&category=&department=&from=&to=&sort=newest&page=` | One page of ranked results with category counts |
| GET | `/api/documents/<id>` | One document |
| POST | `/api/documents` | Add one document or an array (`title`, `content`, `category` required) |
| GET | `/api/suggest?q=` | Completions for the last word typed |
| GET | `/api/stats` | Document count, vocabulary size, barrels, categories, and live performance: RAM (current/peak), startup time, uptime, average/last search and autocomplete times, last indexing time |

## Deployment

**Backend on Render.** `render.yaml` is a Render Blueprint (New → Blueprint → pick this repo).
Or create a Python Web Service by hand with:

- Build command: `python -m indexer.build_index --input data/arxiv_subset_75k.jsonl --out index_data --glove data/glove_subset.txt.gz`
- Start command: `python -m indexer.server --index-dir index_data`
- Environment: `PYTHON_VERSION=3.12.0`, `HOST=0.0.0.0`, `CORS_ORIGIN=https://<your-app>.vercel.app`
- Health check path: `/api/health`

The build takes 1–2 minutes and peaks at about 130 MB of memory; the running server uses about
210 MB with the word vectors, so the free plan is enough. Semantic search uses the bundled GloVe
subset; if the build command leaves out `--glove`, the server adds the vectors itself at start-up
(about 2 s), so related words are always found. Render's disk is wiped on
every deploy and restart, so documents uploaded through the web app do not persist there.

**Frontend on Vercel.** Import the repo, set **Root Directory** to `frontend`
(`frontend/vercel.json` sets the Vite build and the rewrite for client-side routes) and add the
environment variable `VITE_API_URL=https://<your-service>.onrender.com`. Redeploy after changing it,
because Vite bakes it into the bundle. Then set `CORS_ORIGIN` on Render to the Vercel URL.

## PRD checklist

| Requirement | Where |
|---|---|
| Dataset: 45k–150k items, median ≥ 100 words, ≥ 2 metadata fields in ranking | 75,000 arXiv records (CC0), median 150 words (`build_stats.json`); date and categories feed the ranking |
| Lexicon, forward index, inverted index in files (no database) | `lexicon.py`, `forward_index.py`, `inverted_index.py` |
| Single- and multi-word (AND) search | `engine.py` `_rank` |
| Semantic search with GloVe, own matching logic | `embeddings.py` (cosine nearest neighbours), `engine.py` `_related` |
| Autocomplete, 3–5 suggestions < 100 ms | `engine.py` `suggest` (sorted-list prefix search + phrase counts), `/api/suggest` |
| Ranking by frequency, position and metadata | BM25 field weights, early-position bonus, recency bonus in `engine.py` |
| Barrels, only the needed ones loaded | `barrels.py` `BarrelReader` (LRU of 8 barrels) |
| Dynamic addition: JSON file, text file, manual form | Add Content page in `frontend/`, `POST /api/documents`, `engine.py` `add` |
| Index updates do not block searches | `engine.py` `_upload_lock` / `_lock` split |
| Responsive UI with live autocomplete, pagination, add page | `frontend/` |
| Public deployment | Render (API) + Vercel (web app), see Deployment |

## Validation

`tests/test_indexing.py` (Stage 2) verifies:

- token normalization, category handling, and stop-word retention;
- lexicon ID uniqueness, density, stability, and serialization;
- malformed, invalid, and duplicate-record handling;
- per-field term frequencies and abstract positions;
- AND intersection behavior;
- document-store and posting-list random access;
- sorted, unique postings and sorted word IDs;
- equality of all `(document, word)` relationships in the forward and inverted indexes;
- deterministic output across different batch sizes; and
- forced multi-run k-way merging.

`tests/test_barrels.py` (Stage 3) checks contiguous ranges, size balance, equality with the
inverted index for every word, LRU eviction, the word cache, one barrel load per query, and thread safety.

`tests/test_search.py` (Stage 4) checks that title hits outrank abstract hits, non-matching documents
are excluded, scores are in descending order, the top-k limit holds, and unknown words return nothing.
With a hand-written 3-dimensional vector file it also checks that only lexicon words get vectors, vectors
are unit length, related words below the similarity threshold are not added, semantic search finds a
document with a related word while exact matches stay first, and that rebuilding without `--glove`
removes stale vectors.

## Measured results

The following results were obtained from the included sample and the real 75,000-document subset:

| Corpus | Documents | Vocabulary | Forward/inverted pairs | Total build time |
|---|---:|---:|---:|---:|
| Bundled sample | 402 | 305 | 21,858 | ~0.3 s |
| Real arXiv subset | 75,000 | 228,294 | 8,266,452 | 67.62 s |

Search on the 75,000-document index (Python 3.12, warm cache, `Searcher` loaded once in 1.3 s):

| Query | Exact (BM25F) | Semantic |
|---|---:|---:|
| dark matter halo | 30 ms | 505 ms |
| tumour detection | 22 ms | 355 ms |
| neural network training | 41 ms | 361 ms |
| quantum error correction | 43 ms | 377 ms |

Web-app engine (`indexer/engine.py`) on the same index, measured on Windows, Python 3.12:

| PRD target | Measured |
|---|---|
| Single-word query < 500 ms | 16–31 ms for topical words; 210 ms for "the" (in 99 % of documents) |
| 5-word query < 1.5 s | 8 ms for "deep neural network image classification"; 990 ms worst case ("the of and in a") |
| Autocomplete < 100 ms per keystroke | 5–45 ms; at most 35 ms over every keystroke of three typed queries |
| RAM ≤ 2 GB | 209 MB peak with the 75k index, GloVe vectors and searches loaded |
| New document indexed < 1 min | 1,000 uploaded documents indexed in 0.18 s |

Autocomplete skips words that appear in more than 25 % of documents when it narrows the
candidate documents, and reads document frequencies from the `"df"` header of a posting line
instead of decoding the list. Uploads are tokenized outside the search lock and published in
one short step, so searches keep running while documents are being indexed (tested in
`tests/test_engine.py`).

With `--glove`, the vector pass keeps 54,257 of the 228,294 lexicon words (100 dimensions, 21.7 MB).

For the full build, all 75,000 records were accepted: zero malformed, invalid, or duplicate records were reported. The forward and inverted pair counts were identical, providing an additional consistency check.

Generated indexes and the original arXiv download are intentionally ignored by Git. They can be reproduced using the commands above.

## Preparation for later stages

- ranked search reads posting lists through `BarrelReader`;
- first abstract positions are stored but not yet used in ranking;
- document dates are stored in ordinal form for recency scoring;
- `Lexicon`, `InvertedIndexReader`, `BarrelReader`, and `DocStoreReader` provide reusable lookup interfaces; and
- category tokens retain the notation required for category-aware queries.
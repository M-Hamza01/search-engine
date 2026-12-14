"""Shared constants.  Everything that more than one module must agree on lives here."""

# ---------------------------------------------------------------- output files
LEXICON_FILE = "lexicon.json"                 # {"word": word_id, ...}
DOCS_FILE = "docs.jsonl"                      # one JSON document record per line
DOCS_OFFSETS_FILE = "docs.offsets.bin"        # uint64 byte offset of each docs.jsonl line
DOC_LENGTHS_FILE = "doc_lengths.bin"          # uint32 token count of each document (BM25 length norm)
FORWARD_FILE = "forward_index.jsonl"          # one line per document
INVERTED_FILE = "inverted_index.jsonl"        # one line per word, sorted by word_id
INVERTED_OFFSETS_FILE = "inverted.offsets.bin"  # uint64 byte offset of each inverted line
STATS_FILE = "build_stats.json"

# ------------------------------------------------------------- field numbering
# Each (document, word) pair stores one term-frequency counter per field so the
# ranking stage can weight a title hit higher than an abstract hit.
FIELDS = ("title", "authors", "abstract", "categories")
TITLE, AUTHORS, ABSTRACT, CATEGORIES = range(4)

# ------------------------------------------------------------------ entry layout
# Forward index entry : [word_id, tf_title, tf_authors, tf_abstract, tf_categories, first_abstract_pos]
# Inverted posting    : [doc_id,  tf_title, tf_authors, tf_abstract, tf_categories, first_abstract_pos]
# first_abstract_pos is the 0-based token position of the first occurrence of the
# word inside the abstract, or -1 if the word does not occur in the abstract.
NO_POSITION = -1

# Marker in the offsets file for "this word id has no postings".
MISSING_OFFSET = 2**64 - 1


# ------------------------------------------------------------- barrels (Stage 3)
BARRELS_DIR = "barrels"                      # sub-folder of the index folder that holds the barrels
BARRELS_MANIFEST = "barrels.json"            # barrel ranges, sizes and vocabulary metadata
BARREL_FILE = "barrel_{:04d}.jsonl"          # posting lines of one barrel (same format as inverted_index.jsonl)
BARREL_OFFSETS = "barrel_{:04d}.offsets.bin" # uint64 byte offset of each word's line inside its barrel
BARREL_TARGET_BYTES = 8 * 1024 * 1024        # a barrel is closed once it reaches ~8 MB
MAX_OPEN_BARRELS = 8                         # at most this many barrels are kept loaded (LRU)
DEFAULT_MAX_CACHED_POSTINGS = 100_000       # total postings kept in the word cache
BARRELS_FORMAT_VERSION = 1


# ------------------------------------------------------------- ranking (Stage 4)
# BM25F: a word's tf is summed over fields with these weights before saturation.
FIELD_WEIGHTS = (3.0, 2.0, 1.0, 2.0)          # title, authors, abstract, categories
BM25_K1 = 1.2
BM25_B = 0.75

# ------------------------------------------------------ semantic search (Stage 4)
SEMANTIC_VOCAB_FILE = "semantic_vocab.bin"       # uint32 word id of each stored vector
SEMANTIC_VECTORS_FILE = "semantic_vectors.bin"   # float32 unit vectors, one row per stored word
GLOVE_MEMBER = "glove.6B.100d.txt"               # file read from glove.6B.zip
SEMANTIC_MIN_DF = 3              # rarer words are mostly typos / LaTeX debris: no vector
SEMANTIC_MAX_DF_RATIO = 0.2      # words in more than 20% of documents (the, we, ...) get no vector
SEMANTIC_NEIGHBOURS = 5          # related words added per query word
SEMANTIC_MIN_SIM = 0.6           # cosine similarity a related word needs to be added
SEMANTIC_WEIGHT = 0.5            # a related word counts this much (times its similarity)

"""Command line entry point: builds lexicon, forward index and inverted index.

    python -m indexer.build_index --input data/sample_arxiv.jsonl --out index_data
    python -m indexer.build_index --input arxiv_subset_75k.jsonl --out index_data

Pipeline (documents are streamed, never all held in memory):
  pass 1  JSONL -> tokens -> lexicon (in RAM, it is small) + docs.jsonl + forward_index.jsonl
  pass 2  forward_index.jsonl -> inverted_index.jsonl   (external sort-merge)
  pass 3  inverted_index.jsonl -> barrels/              (Stage 3)
  pass 4  GloVe file -> semantic_vectors.bin            (Stage 4, only with --glove)
"""

import argparse
import json
import os
import statistics
import time
from array import array
from collections import Counter

from . import config
from .barrels import build_barrels
from .corpus import DocStoreWriter, iter_documents
from .embeddings import build_vectors
from .forward_index import ForwardIndexWriter, analyze_document
from .inverted_index import build_inverted_index
from .lexicon import Lexicon
from .tokenizer import tokenize


def _peak_memory_mb():
    """Peak RSS of this process in MB (not available on Windows -> None)."""
    try:
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        return None


def build(input_path: str, out_dir: str, limit=None, batch_docs: int = 5000,
          barrel_bytes: int = config.BARREL_TARGET_BYTES, glove_path=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    path = lambda name: os.path.join(out_dir, name)
    skip_stats = Counter()
    lexicon = Lexicon()
    abstract_word_counts = []
    total_tokens = 0
    doc_lengths = array("I")

    # ---------------- pass 1: lexicon + document store + forward index
    t0 = time.perf_counter()
    with DocStoreWriter(path(config.DOCS_FILE), path(config.DOCS_OFFSETS_FILE)) as docs, \
            ForwardIndexWriter(path(config.FORWARD_FILE)) as forward:
        for doc in iter_documents(input_path, limit=limit, stats=skip_stats):
            # One document at a time: tokenize it, give new words lexicon ids, and write its
            # stored record and forward-index line straight to disk.
            n_tokens, entries = analyze_document(doc, lexicon)
            docs.add(doc, n_tokens)
            doc_lengths.append(n_tokens)
            forward.write(doc.doc_id, n_tokens, entries)
            abstract_word_counts.append(len(tokenize(doc.abstract)))
            total_tokens += n_tokens
        n_docs, forward_entries = forward.documents, forward.entries
    lexicon.save(path(config.LEXICON_FILE))
    with open(path(config.DOC_LENGTHS_FILE), "wb") as f:
        doc_lengths.tofile(f)
    t1 = time.perf_counter()

    # ---------------- pass 2: inverted index
    # The forward index (doc -> words) is turned into word -> docs with an external sort-merge,
    # so memory depends on batch_docs, not on the size of the corpus.
    inv = build_inverted_index(path(config.FORWARD_FILE), path(config.INVERTED_FILE),
                               path(config.INVERTED_OFFSETS_FILE), vocab_size=len(lexicon),
                               batch_docs=batch_docs, tmp_dir=out_dir)
    t2 = time.perf_counter()

    # ---------------- pass 3: barrels (barrel_bytes=0 skips this step)
    # The inverted index is cut into ~8 MB files by word-id range; queries open only the ones they need.
    barrels = build_barrels(out_dir, barrel_bytes)["starts"] if barrel_bytes else []

    # ---------------- pass 4: word vectors for semantic search (optional)
    for name in (config.SEMANTIC_VOCAB_FILE, config.SEMANTIC_VECTORS_FILE):
        if os.path.exists(path(name)):
            os.remove(path(name))           # vectors of an older build point at stale word ids
    semantic = build_vectors(out_dir, glove_path) if glove_path else {}

    # Written to build_stats.json: proves the dataset requirements (document count, median
    # words per item) and records build times and file sizes for the report.
    stats = {
        "input": os.path.abspath(input_path),
        "documents": n_docs,
        "skipped_malformed": skip_stats["skipped_malformed"],
        "skipped_invalid": skip_stats["skipped_invalid"],
        "skipped_duplicate": skip_stats["skipped_duplicate"],
        "vocabulary_size": len(lexicon),
        "total_tokens": total_tokens,
        "avg_doc_length": round(total_tokens / n_docs, 2) if n_docs else 0,
        "median_abstract_words": statistics.median(abstract_word_counts) if abstract_word_counts else 0,
        "forward_entries": forward_entries,
        "inverted_postings": inv["postings"],
        "inverted_words": inv["words"],
        "inverted_runs_merged": inv["runs"],
        "seconds_pass1_lexicon_forward": round(t1 - t0, 2),
        "seconds_pass2_inverted": round(t2 - t1, 2),
        "barrels": len(barrels),                                  # number of barrels written
        **semantic,
        "seconds_total": round(time.perf_counter() - t0, 2),      # includes passes 3 and 4
        "peak_memory_mb": _peak_memory_mb(),
        "file_sizes_mb": {
            name: round(os.path.getsize(path(name)) / 1e6, 3)
            for name in (config.LEXICON_FILE, config.DOCS_FILE, config.FORWARD_FILE,
                         config.INVERTED_FILE, config.INVERTED_OFFSETS_FILE)
        },
    }
    with open(path(config.STATS_FILE), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build lexicon, forward index, inverted index and barrels.")
    ap.add_argument("--input", required=True, help="arXiv metadata JSONL file (or subset)")
    ap.add_argument("--out", default="index_data", help="output directory (default: index_data)")
    ap.add_argument("--limit", type=int, default=None, help="index only the first N valid documents")
    ap.add_argument("--batch-docs", type=int, default=5000,
                    help="documents per in-memory batch when building the inverted index")
    ap.add_argument("--barrel-mb", type=float, default=config.BARREL_TARGET_BYTES / 2**20,
                    help="size of one barrel in MB, 0 = no barrels (default: %(default).0f)")
    ap.add_argument("--glove", help="glove.6B.zip (or a GloVe .txt): also build vectors for semantic search")
    args = ap.parse_args(argv)

    stats = build(args.input, args.out, limit=args.limit, batch_docs=args.batch_docs,
                  barrel_bytes=int(args.barrel_mb * 2**20),       # MB -> bytes
                  glove_path=args.glove)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
"""Write the GloVe vectors an index actually uses to a small file that can live in Git.

    python -m indexer.build_index --input data/arxiv_subset_75k.jsonl --out index_data --glove embeddings/glove.6B.zip
    python tools/make_glove_subset.py --index-dir index_data --output data/glove_subset.txt.gz

Why: glove.6B.zip is 820 MB, too big for Git and for a free Render build, so the deployed
API had no word vectors and semantic search could only match word forms.  The index keeps
vectors for about 54k of GloVe's 400k words (lexicon words that are neither typos nor
stop words), so this file holds only those, in GloVe's own text format, gzipped.  The
build reads it like the original: ``--glove data/glove_subset.txt.gz``.

Values are rounded to 4 decimals.  The vectors are unit length, so the rounding changes a
cosine similarity by well under 0.001, far less than the gaps between neighbours.
"""

import argparse
import gzip
import os
import sys
from array import array

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer import config
from indexer.lexicon import Lexicon


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index-dir", default="index_data", help="index built with --glove")
    ap.add_argument("--output", default=os.path.join("data", "glove_subset.txt.gz"))
    args = ap.parse_args(argv)

    p = lambda name: os.path.join(args.index_dir, name)
    lexicon = Lexicon.load(p(config.LEXICON_FILE))
    vocab, flat = array("I"), array("f")
    with open(p(config.SEMANTIC_VOCAB_FILE), "rb") as f:
        vocab.frombytes(f.read())
    with open(p(config.SEMANTIC_VECTORS_FILE), "rb") as f:
        flat.frombytes(f.read())
    if not vocab:
        raise SystemExit(f"{args.index_dir} has no word vectors: build it with --glove first")
    dims = len(flat) // len(vocab)

    # mtime=0 keeps the gzip header fixed, so the same vectors always give the same bytes
    # and an unchanged file never shows up as a Git change.
    with open(args.output, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for row, wid in enumerate(vocab):
            values = " ".join(f"{v:.4f}" for v in flat[row * dims:(row + 1) * dims])
            gz.write(f"{lexicon.id_to_word[wid]} {values}\n".encode("utf-8"))
    print(f"{len(vocab)} words x {dims} dims -> {args.output} ({os.path.getsize(args.output) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

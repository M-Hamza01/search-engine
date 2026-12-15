"""Word vectors for semantic search (Stage 4).

    python -m indexer.embeddings --glove embeddings/glove.6B.zip --index-dir index_data

GloVe (https://nlp.stanford.edu/projects/glove/, Wikipedia + Gigaword, 400k words)
gives every English word a 100-dimensional vector; words with similar meaning point in
similar directions.  We keep vectors only for lexicon words whose document frequency is
in [SEMANTIC_MIN_DF, SEMANTIC_MAX_DF_RATIO * N]: rarer words are mostly typos and LaTeX
debris, more common ones (the, of, we...) carry no topic.  Vectors are unit-normalised,
so cosine similarity is a plain dot product.

Output (in the index folder):
  semantic_vocab.bin    uint32 word id of each kept word
  semantic_vectors.bin  float32 vectors, one row of ``dims`` values per kept word
"""

import argparse
import gzip
import heapq
import io
import math
import os
import re
import zipfile
from array import array
from itertools import repeat
from operator import mul
from typing import Iterator, List, Tuple

from . import config
from .lexicon import Lexicon

_POSTING_HEAD = re.compile(rb'\{"w":(\d+),"df":(\d+)')
# dot product: math.sumprod is C code (Python 3.12+), the fallback is about 5x slower
_dot = getattr(math, "sumprod", lambda a, b: sum(map(mul, a, b)))


def doc_freqs(index_dir: str) -> dict:
    """{word_id: document frequency}, read from the head of every inverted-index line."""
    dfs = {}
    with open(os.path.join(index_dir, config.INVERTED_FILE), "rb") as f:
        for line in f:
            m = _POSTING_HEAD.match(line)
            dfs[int(m[1])] = int(m[2])
    return dfs


def _glove_lines(path: str, member: str) -> Iterator[str]:
    """Lines of a GloVe text file, read straight out of the zip if given one.  A ``.gz`` file
    is the small subset that tools/make_glove_subset.py writes for deployment."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z, z.open(member) as f:
            yield from io.TextIOWrapper(f, encoding="utf-8")
    elif path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield from f
    else:
        with open(path, encoding="utf-8") as f:
            yield from f


def build_vectors(index_dir: str, glove_path: str, member: str = config.GLOVE_MEMBER) -> dict:
    p = lambda name: os.path.join(index_dir, name)
    lexicon = Lexicon.load(p(config.LEXICON_FILE))
    dfs = doc_freqs(index_dir)
    with open(p(config.DOC_LENGTHS_FILE), "rb") as f:
        n_docs = len(f.read()) // array("I").itemsize
    max_df = config.SEMANTIC_MAX_DF_RATIO * n_docs

    vocab, vectors, dims = array("I"), array("f"), None
    # Stream the 400k GloVe lines and keep only words that are in our lexicon and useful
    # (see the module docstring); that keeps the vectors at ~20 MB of RAM instead of ~800 MB.
    for line in _glove_lines(glove_path, member):
        word, *values = line.rstrip().split(" ")
        wid = lexicon.get(word)
        if wid is None or not config.SEMANTIC_MIN_DF <= dfs.get(wid, 0) <= max_df:
            continue
        vec = [float(v) for v in values]
        if dims is None:
            dims = len(vec)
        if len(vec) != dims:
            raise ValueError(f"{glove_path}: vector for {word!r} has {len(vec)} values, expected {dims}")
        # Store unit-length vectors: cosine similarity is then just a dot product at query time.
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vocab.append(wid)
        vectors.extend(v / norm for v in vec)

    with open(p(config.SEMANTIC_VOCAB_FILE), "wb") as f:
        vocab.tofile(f)
    with open(p(config.SEMANTIC_VECTORS_FILE), "wb") as f:
        vectors.tofile(f)
    return {"semantic_words": len(vocab), "semantic_dims": dims or 0}


class WordVectors:
    """Loaded vectors plus a brute-force nearest-neighbour search (cosine similarity)."""

    def __init__(self, index_dir: str):
        self.vocab, flat = array("I"), array("f")
        with open(os.path.join(index_dir, config.SEMANTIC_VOCAB_FILE), "rb") as f:
            self.vocab.frombytes(f.read())
        with open(os.path.join(index_dir, config.SEMANTIC_VECTORS_FILE), "rb") as f:
            flat.frombytes(f.read())
        dims = len(flat) // len(self.vocab) if self.vocab else 0
        self.rows = [flat[i * dims:(i + 1) * dims] for i in range(len(self.vocab))]
        self.row_of = {wid: i for i, wid in enumerate(self.vocab)}
        self._cache = {}   # (word ids, k, min_sim) -> neighbours; repeated queries are free

    def neighbours(self, word_ids, k: int, min_sim: float) -> List[Tuple[int, float]]:
        """Up to ``k`` (word_id, similarity) pairs closest to the average of the vectors of
        ``word_ids``, best first, never one of ``word_ids`` itself.  Averaging keeps the
        context of a multi-word query ("tumour detection" -> tumor, malignant, ...).
        O(V * dims) per call: one dot product per stored word."""
        rows = sorted({self.row_of[w] for w in word_ids if w in self.row_of})
        key = (tuple(rows), k, min_sim)
        if key not in self._cache:
            best = []
            if rows:
                # The query's meaning = the normalised sum of its word vectors; then one dot
                # product per stored word gives every word's cosine similarity to the query.
                centre = [sum(col) for col in zip(*(self.rows[i] for i in rows))]
                norm = math.sqrt(_dot(centre, centre)) or 1.0
                sims = list(map(_dot, repeat([v / norm for v in centre]), self.rows))  # loop runs in C
                for i in rows:
                    sims[i] = -1.0                              # never return a query word
                best = [(self.vocab[j], sims[j]) for j in heapq.nlargest(k, range(len(sims)), key=sims.__getitem__)
                        if sims[j] >= min_sim]
            self._cache[key] = best
        return self._cache[key]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Extract GloVe vectors for the words of an index.")
    ap.add_argument("--glove", required=True, help="glove.6B.zip or an extracted glove .txt file")
    ap.add_argument("--index-dir", default="index_data")
    ap.add_argument("--member", default=config.GLOVE_MEMBER, help="file to read inside the zip")
    args = ap.parse_args(argv)
    print(build_vectors(args.index_dir, args.glove, args.member))


if __name__ == "__main__":
    main()

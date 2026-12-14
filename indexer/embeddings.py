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
import io
import math
import os
import re
import zipfile
from array import array
from typing import Iterator

from . import config
from .lexicon import Lexicon

_POSTING_HEAD = re.compile(rb'\{"w":(\d+),"df":(\d+)')


def doc_freqs(index_dir: str) -> dict:
    """{word_id: document frequency}, read from the head of every inverted-index line."""
    dfs = {}
    with open(os.path.join(index_dir, config.INVERTED_FILE), "rb") as f:
        for line in f:
            m = _POSTING_HEAD.match(line)
            dfs[int(m[1])] = int(m[2])
    return dfs


def _glove_lines(path: str, member: str) -> Iterator[str]:
    """Lines of a GloVe text file, read straight out of the zip if given one."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z, z.open(member) as f:
            yield from io.TextIOWrapper(f, encoding="utf-8")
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
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vocab.append(wid)
        vectors.extend(v / norm for v in vec)

    with open(p(config.SEMANTIC_VOCAB_FILE), "wb") as f:
        vocab.tofile(f)
    with open(p(config.SEMANTIC_VECTORS_FILE), "wb") as f:
        vectors.tofile(f)
    return {"semantic_words": len(vocab), "semantic_dims": dims or 0}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Extract GloVe vectors for the words of an index.")
    ap.add_argument("--glove", required=True, help="glove.6B.zip or an extracted glove .txt file")
    ap.add_argument("--index-dir", default="index_data")
    ap.add_argument("--member", default=config.GLOVE_MEMBER, help="file to read inside the zip")
    args = ap.parse_args(argv)
    print(build_vectors(args.index_dir, args.glove, args.member))


if __name__ == "__main__":
    main()

"""Ranked search (Stage 4): BM25F over the per-field term frequencies in the postings.

    python -m indexer.search --index-dir index_data dark matter halo
    python -m indexer.search --index-dir index_data --top 20 graph neural networks
    python -m indexer.search --index-dir index_data --semantic tumour growth

A document matches if it contains ANY query word; documents containing more of the
words (and rarer ones, in the title, ...) score higher, so the best results come first.

Semantic search (``semantic=True`` / ``--semantic``) also adds the words closest in meaning
to the query as a whole, according to GloVe vectors (indexer.embeddings), e.g.
"tumour detection" -> "tumor", "malignant".  They are scored like query words but weigh only
SEMANTIC_WEIGHT * similarity, so documents using the exact words still come first.
For each query word  score += idf * tf' * (k1 + 1) / (tf' + k1 * (1 - b + b * len / avg_len))
where tf' is the field-weighted term frequency (config.FIELD_WEIGHTS).
"""

import argparse
import heapq
import math
import os
from array import array

from . import config
from .barrels import BarrelReader, barrels_dir
from .corpus import DocStoreReader
from .embeddings import WordVectors
from .inverted_index import InvertedIndexReader
from .lexicon import Lexicon
from .tokenizer import tokenize


class Searcher:
    def __init__(self, index_dir: str):
        p = lambda name: os.path.join(index_dir, name)
        lengths_path = p(config.DOC_LENGTHS_FILE)
        if not os.path.exists(lengths_path):
            raise FileNotFoundError(f"{lengths_path} missing: rebuild the index with indexer.build_index")
        self.lexicon = Lexicon.load(p(config.LEXICON_FILE))
        self.lengths = array("I")
        with open(lengths_path, "rb") as f:
            self.lengths.frombytes(f.read())
        self.n_docs = len(self.lengths)
        self.avg_len = (sum(self.lengths) / self.n_docs) if self.n_docs else 0.0
        if os.path.isdir(barrels_dir(index_dir)):
            self.inverted = BarrelReader(index_dir)
        else:
            self.inverted = InvertedIndexReader(p(config.INVERTED_FILE), p(config.INVERTED_OFFSETS_FILE))
        self.docs = DocStoreReader(p(config.DOCS_FILE), p(config.DOCS_OFFSETS_FILE))
        self.vectors = WordVectors(index_dir) if os.path.exists(p(config.SEMANTIC_VECTORS_FILE)) else None

    def query_terms(self, query: str, semantic: bool = False) -> dict:
        """{word_id: weight}: query words found in the lexicon weigh 1; with ``semantic`` up to
        SEMANTIC_NEIGHBOURS words related to the whole query are added, weighing SEMANTIC_WEIGHT * similarity."""
        terms = {wid: 1.0 for wid in (self.lexicon.get(t) for t in tokenize(query)) if wid is not None}
        if semantic:
            if self.vectors is None:
                raise RuntimeError("no word vectors in this index: run python -m indexer.embeddings first")
            for related, sim in self.vectors.neighbours(list(terms), config.SEMANTIC_NEIGHBOURS,
                                                        config.SEMANTIC_MIN_SIM):
                terms[related] = config.SEMANTIC_WEIGHT * sim
        return terms

    def scores(self, query: str, semantic: bool = False) -> dict:
        """{doc_id: BM25F score} for every document containing at least one query term."""
        k1, b, w = config.BM25_K1, config.BM25_B, config.FIELD_WEIGHTS
        lengths, avg_len, n = self.lengths, self.avg_len, self.n_docs
        scores = {}
        for word_id, weight in self.query_terms(query, semantic).items():
            postings = self.inverted.postings(word_id)
            df = len(postings)
            # idf: a word found in few documents says more about them than a common one.
            idf = weight * math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, t, a, ab, c, _pos in postings:
                # tf' = field-weighted count; BM25 saturates it (the 10th repeat adds little)
                # and divides by relative document length (long abstracts do not win by size).
                tf = w[0] * t + w[1] * a + w[2] * ab + w[3] * c
                norm = k1 * (1 - b + b * lengths[doc_id] / avg_len)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (k1 + 1) / (tf + norm)
        return scores

    def search(self, query: str, top: int = 10, semantic: bool = False) -> tuple:
        """``(number of matching docs, [(score, document dict), ...])``, best ``top`` first."""
        scores = self.scores(query, semantic)
        # ties broken by lower doc id so results are deterministic
        best = heapq.nsmallest(top, scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return len(scores), [(score, self.docs.get(doc_id)) for doc_id, score in best]

    def close(self) -> None:
        self.inverted.close()
        self.docs.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ranked (BM25F) search over a built index.")
    ap.add_argument("query", nargs="+")
    ap.add_argument("--index-dir", default="index_data")
    ap.add_argument("--top", type=int, default=10, help="number of results to print")
    ap.add_argument("--semantic", action="store_true", help="also match words related in meaning (GloVe)")
    args = ap.parse_args(argv)

    query = " ".join(args.query)
    with Searcher(args.index_dir) as s:
        if args.semantic:
            related = [f"{s.lexicon.id_to_word[wid]} ({weight:.2f})"
                       for wid, weight in s.query_terms(query, semantic=True).items() if weight < 1]
            print("related words: " + (", ".join(related) or "none"))
        total, results = s.search(query, args.top, args.semantic)
        print(f"{total} matching documents for {query!r}")
        for rank, (score, d) in enumerate(results, 1):
            print(f"{rank:>3}. {score:6.2f}  {d['id']:<18} {d['title'][:80]}")


if __name__ == "__main__":
    main()

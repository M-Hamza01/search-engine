"""Lookup time: one big inverted index vs barrels.

    python tools/benchmark_barrels.py --index-dir index_data

Project targets: 1 word < 500 ms, 5 words < 1.5 s.
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer import config
from indexer.barrels import BarrelReader
from indexer.inverted_index import InvertedIndexReader


def average_ms(fetch, queries) -> float:
    """Average milliseconds that ``fetch`` needs for one query."""
    t0 = time.perf_counter()
    for q in queries:
        fetch(q)
    return (time.perf_counter() - t0) * 1000 / len(queries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", default="index_data")
    ap.add_argument("--queries", type=int, default=200, help="random queries per query length")
    args = ap.parse_args()
    p = lambda name: os.path.join(args.index_dir, name)

    with InvertedIndexReader(p(config.INVERTED_FILE), p(config.INVERTED_OFFSETS_FILE)) as mono, \
            BarrelReader(args.index_dir, max_cached_postings=0) as barrels:   # no cache: measure the disk
        rng = random.Random(42)                                        # same queries every run
        print("%d barrels\nwords  monolithic ms  barrels ms" % barrels.manifest["num_barrels"])
        for n in (1, 2, 3, 5):
            queries = [[rng.randrange(barrels.vocab_size) for _ in range(n)] for _ in range(args.queries)]
            mono_ms = average_ms(lambda q: [mono.postings(w) for w in q], queries)
            barrel_ms = average_ms(barrels.postings_many, queries)
            print("%5d  %13.3f  %10.3f" % (n, mono_ms, barrel_ms))


if __name__ == "__main__":
    main()
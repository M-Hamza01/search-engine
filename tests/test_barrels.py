"""Tests for Stage 3 (barrels).  Run from the project root:   python -m unittest discover -s tests -v"""

import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer import config
from indexer.barrels import BarrelReader, build_barrels, verify_barrels
from indexer.build_index import build
from indexer.inverted_index import InvertedIndexReader

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample_arxiv.jsonl")  # Stage 2 sample
SMALL = 20_000                                        # bytes, so the sample splits into many barrels


class BarrelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build the sample index once with small barrels; every test reuses it."""
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = cls._tmp.name
        cls.stats = build(SAMPLE, cls.dir, barrel_bytes=SMALL)
        cls.mono = InvertedIndexReader(os.path.join(cls.dir, config.INVERTED_FILE),
                                       os.path.join(cls.dir, config.INVERTED_OFFSETS_FILE))
        cls.reader = BarrelReader(cls.dir)
        cls.vocab = cls.reader.vocab_size

    @classmethod
    def tearDownClass(cls):
        cls.mono.close()
        cls.reader.close()
        cls._tmp.cleanup()

    def test_ranges_are_contiguous_and_start_at_zero(self):
        starts = self.reader.manifest["starts"]
        self.assertGreater(len(starts), 5)                       # really split into many barrels
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts, sorted(set(starts)))            # strictly increasing
        self.assertEqual(self.stats["barrels"], len(starts))

    def test_barrels_are_balanced_by_size(self):
        folder = os.path.join(self.dir, config.BARRELS_DIR)
        sizes = [os.path.getsize(os.path.join(folder, config.BARREL_FILE.format(b)))
                 for b in range(len(self.reader.manifest["starts"]) - 1)]   # the last barrel holds the rest
        self.assertTrue(all(SMALL <= s < 3 * SMALL for s in sizes))

    def test_every_word_matches_the_inverted_index(self):
        self.assertTrue(verify_barrels(self.dir)["ok"])

    def test_barrel_of_and_unknown_words(self):
        for b, start in enumerate(self.reader.manifest["starts"]):
            self.assertEqual(self.reader.barrel_of(start), b)
        self.assertIsNone(self.reader.barrel_of(-1))
        self.assertEqual(self.reader.postings(self.vocab), [])  # one past the last word id

    def test_lru_keeps_at_most_max_open_barrels(self):
        with BarrelReader(self.dir, max_loaded_barrels=2, max_cached_postings=0) as r:
            for start in r.manifest["starts"]:                               # touch every barrel once
                r.postings(start)
                self.assertLessEqual(len(r.loaded_barrel_ids()), 2)
            self.assertEqual(r.loaded_barrel_ids(), [len(r.manifest["starts"]) - 2, len(r.manifest["starts"]) - 1])

    def test_query_opens_each_barrel_once(self):
        with BarrelReader(self.dir, max_cached_postings=0) as r:
            words = [3, 0, 1, 3]                                 # all in barrel 0, with a repeat
            self.assertEqual(sorted(r.postings_many(words)), [0, 1, 3])
            self.assertEqual(r.loaded_barrel_ids(), [0])
            self.assertEqual(r.counters["barrel_loads"], 1)

    def test_word_cache_returns_the_same_list(self):
        self.assertIs(self.reader.postings(5), self.reader.postings(5))

    def test_threads_get_correct_results(self):
        expected = [self.mono.postings(w) for w in range(self.vocab)]
        errors = []
        with BarrelReader(self.dir, max_loaded_barrels=2, max_cached_postings=0) as r:   # forces constant eviction
            def work(seed):
                errors.extend(w for w in range(seed, self.vocab, 6) if r.postings(w) != expected[w])
            threads = [threading.Thread(target=work, args=(s,)) for s in range(6)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(errors, [])

    def test_rebuild_with_bigger_barrels_and_no_barrels(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(build(SAMPLE, d, barrel_bytes=10**9)["barrels"], 1)   # one big barrel
            self.assertTrue(verify_barrels(d)["ok"])
            self.assertFalse(os.path.exists(os.path.join(d, config.BARRELS_DIR + ".tmp")))
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(build(SAMPLE, d, barrel_bytes=0)["barrels"], 0)       # step skipped
        with self.assertRaises(ValueError):
            build_barrels(self.dir, target_bytes=0)


if __name__ == "__main__":
    unittest.main()
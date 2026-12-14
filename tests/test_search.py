"""Tests for Stage 4 ranked search.  Run:  python -m unittest discover -s tests -v"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer.build_index import build
from indexer.search import Searcher
from test_indexing import SAMPLE, write_jsonl


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = cls._tmp.name
        recs = [  # "graph" only in the abstract, once in the title, and absent
            {"id": "abs", "title": "Trees", "authors": "Ann Lee", "categories": "cs.DS",
             "abstract": "A study of trees and one graph."},
            {"id": "title", "title": "Graph colouring", "authors": "Bob Ray", "categories": "cs.DS",
             "abstract": "A study of colouring and trees."},
            {"id": "none", "title": "Heaps", "authors": "Cy Day", "categories": "cs.DS",
             "abstract": "A study of heaps and trees."},
        ]
        write_jsonl(os.path.join(d, "in.jsonl"), recs)
        build(os.path.join(d, "in.jsonl"), os.path.join(d, "tiny"))
        build(SAMPLE, os.path.join(d, "sample"))
        cls.tiny = Searcher(os.path.join(d, "tiny"))
        cls.sample = Searcher(os.path.join(d, "sample"))

    @classmethod
    def tearDownClass(cls):
        cls.tiny.close()
        cls.sample.close()
        cls._tmp.cleanup()

    def test_title_hit_beats_abstract_hit_and_non_matches_excluded(self):
        total, results = self.tiny.search("graph")
        self.assertEqual(total, 2)
        self.assertEqual([d["id"] for _, d in results], ["title", "abs"])

    def test_scores_descending_and_top_limit(self):
        total, results = self.sample.search("query retrieval ranking", top=7)
        self.assertGreater(total, 7)
        self.assertEqual(len(results), 7)
        scores = [s for s, _ in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_best_match_first_and_unknown_words(self):
        _, results = self.sample.search("coisotropic Poisson morphisms")
        self.assertEqual(results[0][1]["id"], "1608.01482")
        self.assertEqual(self.sample.search("zzzunknownword"), (0, []))


if __name__ == "__main__":
    unittest.main()

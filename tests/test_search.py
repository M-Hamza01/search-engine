"""Tests for Stage 4 ranked and semantic search.  Run:  python -m unittest discover -s tests -v"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer import config
from indexer.build_index import build
from indexer.embeddings import WordVectors
from indexer.search import Searcher

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample_arxiv.jsonl")


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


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



class SemanticTests(unittest.TestCase):
    """A 3-document corpus and a hand-written 3-dimensional "GloVe" file."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = cls._tmp.name
        write_jsonl(os.path.join(d, "in.jsonl"), [
            {"id": "uk", "title": "Tumour imaging", "abstract": "We image a tumour."},
            {"id": "us", "title": "Tumor growth", "abstract": "A tumor grows."},
            {"id": "piano", "title": "Piano music", "abstract": "We play piano."},
        ])
        cls.glove = os.path.join(d, "glove.txt")
        with open(cls.glove, "w", encoding="utf-8") as f:
            f.write("tumour 1 0 0\ntumor 0.95 0.1 0\npiano 0 0 2\nnotinlexicon 1 1 1\n")
        cls.out = os.path.join(d, "idx")
        # the tiny corpus would fail the real document-frequency limits
        with mock.patch.object(config, "SEMANTIC_MIN_DF", 1),                 mock.patch.object(config, "SEMANTIC_MAX_DF_RATIO", 1.0):
            cls.stats = build(os.path.join(d, "in.jsonl"), cls.out, glove_path=cls.glove)
        cls.s = Searcher(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.s.close()
        cls._tmp.cleanup()

    def test_only_lexicon_words_kept_and_unit_length(self):
        self.assertEqual(self.stats["semantic_words"], 3)
        self.assertEqual(self.stats["semantic_dims"], 3)
        for row in WordVectors(self.out).rows:
            self.assertAlmostEqual(sum(v * v for v in row), 1.0, places=5)

    def test_neighbours_above_threshold_only(self):
        tumour = self.s.lexicon.get("tumour")
        related = self.s.vectors.neighbours([tumour], 5, config.SEMANTIC_MIN_SIM)
        self.assertEqual([self.s.lexicon.id_to_word[w] for w, _ in related], ["tumor"])

    def test_semantic_finds_related_word_but_exact_match_first(self):
        self.assertEqual([d["id"] for _, d in self.s.search("tumour")[1]], ["uk"])
        self.assertEqual([d["id"] for _, d in self.s.search("tumour", semantic=True)[1]], ["uk", "us"])

    def test_rebuild_without_glove_removes_stale_vectors(self):
        out = os.path.join(self._tmp.name, "plain")
        build(os.path.join(self._tmp.name, "in.jsonl"), out, glove_path=self.glove)
        build(os.path.join(self._tmp.name, "in.jsonl"), out)
        self.assertFalse(os.path.exists(os.path.join(out, config.SEMANTIC_VECTORS_FILE)))
        with Searcher(out) as s, self.assertRaises(RuntimeError):
            s.search("tumour", semantic=True)


if __name__ == "__main__":
    unittest.main()

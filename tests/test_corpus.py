"""Tests for corpus reading and forward indexing."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer.config import NO_POSITION
from indexer.corpus import Document, date_ordinal, iter_documents
from indexer.forward_index import analyze_document
from indexer.lexicon import Lexicon


class CorpusEdgeCaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "docs.jsonl")

    def write(self, text):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_empty_file(self):
        self.write("")
        self.assertEqual(list(iter_documents(self.path)), [])

    def test_limit(self):
        self.write("".join(json.dumps({"id": str(i), "title": "paper"}) + "\n" for i in range(5)))
        self.assertEqual(len(list(iter_documents(self.path, limit=2))), 2)

    def test_bad_dates_become_zero(self):
        self.assertEqual(date_ordinal("2026-02-30"), 0)
        self.assertEqual(date_ordinal(None), 0)


class ForwardIndexPositionTests(unittest.TestCase):
    def test_counts_and_first_abstract_position(self):
        lexicon = Lexicon()
        doc = Document(0, "1", "graph", "", "", "", "tree graph tree")
        total, entries = analyze_document(doc, lexicon)
        by_word = {lexicon.id_to_word[e[0]]: e[1:] for e in entries}
        self.assertEqual(total, 4)
        self.assertEqual(by_word["graph"], [1, 0, 1, 0, 1])
        self.assertEqual(by_word["tree"], [0, 0, 2, 0, 0])

    def test_title_only_word_has_no_abstract_position(self):
        _, entries = analyze_document(Document(0, "1", "graph", "", "", "", ""), Lexicon())
        self.assertEqual(entries[0][-1], NO_POSITION)


if __name__ == "__main__":
    unittest.main()

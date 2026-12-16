"""Edge cases of saving and loading the lexicon."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer.lexicon import Lexicon


class LexiconFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "lexicon.json")

    def test_gap_in_ids_is_rejected(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write('{"alpha": 0, "beta": 0}')
        with self.assertRaises(ValueError):
            Lexicon.load(self.path)

    def test_new_words_after_reload_get_next_id(self):
        lexicon = Lexicon()
        lexicon.get_or_add("alpha")
        lexicon.save(self.path)
        loaded = Lexicon.load(self.path)
        self.assertEqual(loaded.get_or_add("beta"), 1)
        self.assertEqual(loaded.get("alpha"), 0)

    def test_unknown_word(self):
        self.assertIsNone(Lexicon().get("missing"))


if __name__ == "__main__":
    unittest.main()

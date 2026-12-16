"""Edge cases of the tokenizer."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from indexer.tokenizer import tokenize, tokenize_categories


class TokenizerEdgeCaseTests(unittest.TestCase):
    def test_length_limits(self):
        self.assertEqual(tokenize("a ab " + "x" * 40 + " " + "y" * 41), ["ab", "x" * 40])

    def test_hyphens_split_words(self):
        self.assertEqual(tokenize("Maurer--Cartan state-of-the-art"),
                         ["maurer", "cartan", "state", "of", "the", "art"])

    def test_digits_are_kept(self):
        self.assertEqual(tokenize("GPT4 in 2026"), ["gpt4", "in", "2026"])

    def test_category_without_subcategory(self):
        self.assertEqual(tokenize_categories("quant-ph"), ["quant-ph"])


if __name__ == "__main__":
    unittest.main()

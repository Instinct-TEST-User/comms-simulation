"""The course's Huffman rule, checked on the notebook example and on its own tests.

The rule is the one written in the course notes: keep the symbols in one
column, most probable first, merge the two entries at the bottom, write the new
total above any entry that already holds the same probability, give the upper
branch 0 and the lower branch 1, and read the codewords off the finished tree.
"""

import unittest
from math import log2

from infotheory.prefix import (
    build_huffman_codebook,
    build_huffman_tree,
    codebook_from_tree,
    huffman_merges,
    merge_order,
    validate_prefix_codebook,
)

NOTEBOOK = {"m1": 40, "m2": 20, "m3": 10, "m4": 10, "m5": 10, "m6": 10}
NOTEBOOK_CODEWORDS = {"m1": "00", "m2": "11", "m3": "010", "m4": "011",
                      "m5": "100", "m6": "101"}


def _column(frequencies):
    """The column the merge starts from: most probable first, then symbol order."""
    return sorted(frequencies, key=lambda symbol: (-frequencies[symbol], symbol))


class NotebookExampleTests(unittest.TestCase):
    """The six symbols from the notebook page, and every check the course lists."""

    def setUp(self):
        self.total = sum(NOTEBOOK.values())
        self.codebook = build_huffman_codebook(NOTEBOOK)
        self.steps = huffman_merges(NOTEBOOK)
        self.root = build_huffman_tree(NOTEBOOK)

    def test_the_codewords_are_the_ones_written_in_the_notebook(self):
        self.assertEqual(self.codebook, NOTEBOOK_CODEWORDS)

    def test_the_probabilities_sum_to_one(self):
        probabilities = [count / self.total for count in NOTEBOOK.values()]
        self.assertAlmostEqual(sum(probabilities), 1.0, places=12)

    def test_every_step_merges_the_two_lowest_entries(self):
        self.assertEqual(len(self.steps), len(NOTEBOOK) - 1)
        for step in self.steps:
            with self.subTest(step=step.step):
                self.assertGreaterEqual(step.upper.weight, step.lower.weight)
                others = [node for node in step.column if node is not step.parent]
                self.assertTrue(all(node.weight >= step.lower.weight for node in others),
                                "a lower entry was left in the column")
                self.assertEqual(step.parent.weight, step.upper.weight + step.lower.weight)

    def test_the_new_total_is_written_above_entries_of_the_same_probability(self):
        for step in self.steps:
            with self.subTest(step=step.step):
                place = list(step.column).index(step.parent)
                above = step.column[:place]
                below = step.column[place + 1:]
                self.assertTrue(all(node.weight > step.parent.weight for node in above))
                self.assertTrue(all(node.weight <= step.parent.weight for node in below))

    def test_the_column_keeps_its_descending_order_after_every_merge(self):
        for step in self.steps:
            weights = [node.weight for node in step.column]
            self.assertEqual(weights, sorted(weights, reverse=True))

    def test_there_is_one_root(self):
        self.assertEqual(self.root.weight, self.total)
        self.assertEqual(len(merge_order(self.root)), len(NOTEBOOK) - 1)

    def test_one_codeword_per_symbol_and_the_tree_gives_them(self):
        self.assertEqual(len(self.codebook), len(NOTEBOOK))
        self.assertEqual(len(set(self.codebook.values())), len(NOTEBOOK))
        self.assertEqual(codebook_from_tree(self.root), self.codebook)

    def test_the_code_is_prefix_free(self):
        validate_prefix_codebook(self.codebook)

    def test_the_weighted_average_length_matches_the_codeword_lengths(self):
        weighted = sum(NOTEBOOK[symbol] * len(word) for symbol, word in self.codebook.items())
        average = weighted / self.total
        self.assertAlmostEqual(average, 2.4, places=12)
        entropy = -sum((count / self.total) * log2(count / self.total)
                       for count in NOTEBOOK.values())
        self.assertAlmostEqual(entropy, 2.3219, places=4)
        self.assertLessEqual(entropy, average)


class EqualProbabilityTests(unittest.TestCase):
    def test_four_equal_symbols_take_the_upper_row_first(self):
        self.assertEqual(build_huffman_codebook({"a": 1, "b": 1, "c": 1, "d": 1}),
                         {"a": "00", "b": "01", "c": "10", "d": "11"})

    def test_six_equal_symbols(self):
        codebook = build_huffman_codebook({name: 1 for name in "abcdef"})
        self.assertEqual(codebook, {"c": "000", "d": "001", "e": "010",
                                    "f": "011", "a": "10", "b": "11"})

    def test_a_single_symbol_gets_zero(self):
        self.assertEqual(build_huffman_codebook({"only": 3}), {"only": "0"})


class RepeatedTotalTests(unittest.TestCase):
    """Merges that keep landing on a probability already in the column."""

    def setUp(self):
        self.frequencies = {"m1": 4, "m2": 4, "m3": 2, "m4": 2,
                            "m5": 1, "m6": 1, "m7": 1, "m8": 1}
        self.steps = huffman_merges(self.frequencies)
        self.codebook = build_huffman_codebook(self.frequencies)

    def test_the_repeated_totals_keep_the_course_order(self):
        totals = [step.parent.weight for step in self.steps]
        self.assertEqual(totals, [2, 2, 4, 4, 8, 8, 16])
        columns = [[node.weight for node in step.column] for step in self.steps]
        self.assertEqual(columns, [[4, 4, 2, 2, 2, 1, 1], [4, 4, 2, 2, 2, 2], [4, 4, 4, 2, 2],
                                   [4, 4, 4, 4], [8, 4, 4], [8, 8], [16]])

    def test_the_codewords_follow_from_the_tree(self):
        self.assertEqual(codebook_from_tree(build_huffman_tree(self.frequencies)), self.codebook)
        self.assertEqual(self.codebook, {"m1": "10", "m2": "11", "m3": "010", "m4": "011",
                                         "m5": "0000", "m6": "0001", "m7": "0010", "m8": "0011"})

    def test_the_new_total_sits_above_the_equal_entry(self):
        for step in self.steps:
            place = list(step.column).index(step.parent)
            self.assertTrue(all(node.weight > step.parent.weight
                                for node in step.column[:place]))


class EncodingAndDecodingTests(unittest.TestCase):
    """The encoder and the decoder must both use the tree's codebook."""

    def test_a_text_round_trips_with_the_new_rule(self):
        from infotheory.text_codec import decode_text, encode_text

        message = "information theory shows how a message survives a noisy channel"
        encoding = encode_text(message, "huffman")
        self.assertEqual(encoding.codebook, build_huffman_codebook(encoding.statistics.frequencies))
        self.assertEqual(decode_text(encoding.encoded_bits, encoding.codebook, len(message)),
                         message)

    def test_the_reported_average_length_is_the_weighted_codeword_length(self):
        from infotheory.text_codec import encode_text

        encoding = encode_text("aaaabbccd", "huffman")
        counts = encoding.statistics.frequencies
        total = sum(counts.values())
        weighted = sum(counts[symbol] * len(word) for symbol, word in encoding.codebook.items())
        self.assertAlmostEqual(encoding.statistics.average_code_length, weighted / total, places=12)


if __name__ == "__main__":
    unittest.main()

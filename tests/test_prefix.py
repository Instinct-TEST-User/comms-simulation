"""Tests for the shared Huffman builder and prefix decoder."""

import unittest
from math import log2
from unittest.mock import patch

from infotheory.prefix import (
    DEFAULT_PREFIX_LIMITS,
    PrefixLimits,
    build_huffman_codebook,
    build_huffman_tree,
    merge_order,
    decode_prefix,
    iter_decode_prefix,
    validate_prefix_codebook,
)


class HuffmanTests(unittest.TestCase):
    def test_group_b_average_code_length(self):
        frequencies = {"a0": 50, "a1": 30, "a2": 15, "a3": 5}
        codebook = build_huffman_codebook(frequencies)
        validate_prefix_codebook(codebook)
        total = sum(frequencies.values())
        weighted_length = sum(count * len(codebook[symbol]) for symbol, count in frequencies.items())
        average_length = weighted_length / total
        self.assertAlmostEqual(average_length, 1.7)

    def test_equal_frequency_puts_the_new_merge_above_the_existing_value(self):
        # a and b merge first, and the total 2 is written above c, which already
        # holds 2, so the new total is the first selected of the final merge and
        # takes the upper branch.
        expected = {"a": "00", "b": "01", "c": "1"}
        self.assertEqual(build_huffman_codebook({"c": 2, "b": 1, "a": 1}), expected)
        self.assertEqual(build_huffman_codebook({"a": 1, "c": 2, "b": 1}), expected)

    def test_tuple_symbols_use_lexicographic_order(self):
        first, second, third = (1, -2), (1, 2), (2, -3)
        codebook = build_huffman_codebook({third: 2, second: 1, first: 1})
        self.assertEqual(codebook, {first: "00", second: "01", third: "1"})
        self.assertEqual(decode_prefix("00101", codebook), [first, third, second])

    def test_non_orderable_symbols_use_key_for_leaves_and_subtrees(self):
        first, second, third = object(), object(), object()
        frequencies = {third: 2, second: 1, first: 1}
        order = {first: 1, second: 2, third: 3}
        expected = {first: "00", second: "01", third: "1"}
        codebook = build_huffman_codebook(frequencies, symbol_order_key=order.__getitem__)
        self.assertEqual(codebook, expected)
        self.assertEqual(decode_prefix("00101", codebook, 3), [first, third, second])
        reordered = dict(reversed(frequencies.items()))
        self.assertEqual(build_huffman_codebook(reordered, symbol_order_key=order.__getitem__), expected)

    def test_equal_order_keys_use_node_creation_order(self):
        first, second, third = object(), object(), object()
        frequencies = {first: 1, second: 1, third: 2}
        codebook = build_huffman_codebook(frequencies, symbol_order_key=lambda symbol: 0)
        self.assertEqual(codebook, {first: "00", second: "01", third: "1"})

    def test_lecture_worked_example(self):
        """Dr Panwar's lecture 6 example, merge above equals."""
        frequencies = {"s0": 4, "s1": 2, "s2": 2, "s3": 1, "s4": 1}
        codebook = build_huffman_codebook(frequencies)
        self.assertEqual(codebook,
                         {"s0": "00", "s1": "10", "s2": "11", "s3": "010", "s4": "011"})
        total = sum(frequencies.values())
        average = sum(len(codebook[s]) * c for s, c in frequencies.items()) / total
        self.assertAlmostEqual(average, 2.2, places=9)
        entropy = -sum((c / total) * log2(c / total) for c in frequencies.values())
        self.assertAlmostEqual(entropy, 2.12193, places=5)
        self.assertAlmostEqual(entropy / average * 100, 96.4513, places=4)

    def test_the_sheet_problem_the_partner_sent(self):
        """X1 .30, X3 .25, X5 .25, X2 .15, X4 .05, worked on his handwritten sheet."""
        frequencies = {"X1": 6, "X3": 5, "X5": 5, "X2": 3, "X4": 1}
        codebook = build_huffman_codebook(frequencies)
        self.assertEqual(codebook,
                         {"X1": "00", "X3": "01", "X5": "10", "X2": "110", "X4": "111"})
        validate_prefix_codebook(codebook)
        root = build_huffman_tree(frequencies)
        # X4 + X2 = 0.20, that with X5 = 0.45, X1 + X3 = 0.55, then 0.45 + 0.55.
        self.assertEqual([node.weight for node in merge_order(root)], [4, 9, 11, 20])
        total = sum(frequencies.values())
        average = sum(len(codebook[s]) * c for s, c in frequencies.items()) / total
        self.assertAlmostEqual(average, 2.2, places=9)

    def test_of_two_equal_rows_the_upper_one_is_taken_first(self):
        """Equal probabilities keep their order: the upper row is the first selected."""
        self.assertEqual(build_huffman_codebook({"a": 1, "b": 1, "c": 1, "d": 1}),
                         {"a": "00", "b": "01", "c": "10", "d": "11"})

    def test_rejects_non_orderable_symbols_without_suitable_key(self):
        frequencies = {object(): 1, object(): 2}
        with self.assertRaisesRegex(TypeError, "Supply symbol_order_key"):
            build_huffman_codebook(frequencies)
        with self.assertRaisesRegex(TypeError, "Supply symbol_order_key"):
            build_huffman_codebook({frozenset({1}): 1, frozenset({2}): 2})
        with self.assertRaisesRegex(TypeError, "symbol_order_key must return mutually orderable values"):
            build_huffman_codebook(frequencies, symbol_order_key=lambda symbol: symbol)

    def test_empty_and_singleton_alphabets(self):
        self.assertEqual(build_huffman_codebook({}), {})
        self.assertEqual(build_huffman_codebook({"x": 4}), {"x": "0"})

    def test_rejects_invalid_frequencies(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                build_huffman_codebook({"a": count})


class PrefixTests(unittest.TestCase):
    def test_rejects_each_default_codebook_limit_before_allocating_a_trie_node(self):
        limits = DEFAULT_PREFIX_LIMITS
        cases = (
            ({index: f"{index:014b}" for index in range(limits.max_symbols + 1)}, "8192 symbols"),
            ({"a": "0" * (limits.max_codeword_bits + 1)}, "4096 bits"),
            ({index: f"{index:012b}" + "0" * (limits.max_codeword_bits - 12)
              for index in range(16)}, "65536 nodes"),
        )
        for codebook, message in cases:
            with self.subTest(limit=message), patch("infotheory.prefix._PrefixNode") as node:
                with self.assertRaisesRegex(ValueError, message):
                    decode_prefix("", codebook)
                with self.assertRaisesRegex(ValueError, message):
                    validate_prefix_codebook(codebook)
                node.assert_not_called()

    def test_accepts_codebook_at_configured_limits(self):
        limits = PrefixLimits(max_symbols=3, max_codeword_bits=2, max_trie_nodes=6)
        codebook = {"a": "0", "b": "10", "c": "11"}
        validate_prefix_codebook(codebook, limits=limits)
        self.assertEqual(decode_prefix("01110", codebook, 3, limits=limits), ["a", "c", "b"])

    def test_decodes_variable_length_codes(self):
        codebook = {"a": "0", "b": "10", "c": "11"}
        validate_prefix_codebook(codebook)
        self.assertEqual(decode_prefix("011100", codebook, 4), ["a", "c", "b", "a"])

    def test_incremental_limit_yields_valid_prefix_before_rejecting_excess(self):
        codebook = {"a": "0", "b": "10"}
        self.assertEqual(list(iter_decode_prefix("010", codebook, max_decoded_symbols=2)), ["a", "b"])
        symbols = iter_decode_prefix("0100X", codebook, max_decoded_symbols=2)
        self.assertEqual(next(symbols), "a")
        self.assertEqual(next(symbols), "b")
        with self.assertRaisesRegex(ValueError, "maximum decoded symbol count"):
            next(symbols)

    def test_incremental_limit_accepts_zero_and_rejects_invalid_values(self):
        self.assertEqual(list(iter_decode_prefix("", {}, max_decoded_symbols=0)), [])
        for limit in (-1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                list(iter_decode_prefix("", {}, max_decoded_symbols=limit))

    def test_accepts_empty_and_generic_singleton_codebooks(self):
        validate_prefix_codebook({})
        self.assertEqual(decode_prefix("", {}, 0), [])
        self.assertEqual(decode_prefix("1010", {None: "10"}, 2), [None, None])

    def test_rejects_invalid_codebooks_before_reading_payload(self):
        cases = (
            {"a": ""}, {"a": "02"}, {"a": 0},
            {"a": "0", "b": "0"},
            {"a": "0", "b": "01"}, {"b": "01", "a": "0"},
        )
        for codebook in cases:
            with self.subTest(codebook=codebook):
                with self.assertRaises(ValueError):
                    validate_prefix_codebook(codebook)
                with self.assertRaises(ValueError):
                    decode_prefix("", codebook, 0)

    def test_rejects_invalid_bits_and_prefixes(self):
        codebook = {"a": "0", "b": "10"}
        for bits in ("0x", "0\n", "0\u0661", b"0"):
            with self.subTest(bits=bits), self.assertRaisesRegex(ValueError, "binary|other than"):
                decode_prefix(bits, codebook, 2)
        with self.assertRaisesRegex(ValueError, "invalid codeword prefix"):
            decode_prefix("11", codebook, 1)

    def test_rejects_incomplete_codewords(self):
        with self.assertRaisesRegex(ValueError, "incomplete codeword"):
            decode_prefix("01", {"a": "0", "b": "10"}, 2)

    def test_rejects_extra_bits_even_without_a_complete_extra_codeword(self):
        codebook = {"a": "0", "b": "10"}
        for bits in ("00", "01"):
            with self.subTest(bits=bits), self.assertRaisesRegex(ValueError, "Extra bits"):
                decode_prefix(bits, codebook, 1)
        with self.assertRaisesRegex(ValueError, "Extra bits"):
            decode_prefix("0", {}, 0)

    def test_rejects_incorrect_counts(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            decode_prefix("0", {"a": "0"}, 2)
        with self.assertRaisesRegex(ValueError, "does not match"):
            decode_prefix("", {}, 1)
        for count in (-1, 1.0, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                decode_prefix("0", {"a": "0"}, count)

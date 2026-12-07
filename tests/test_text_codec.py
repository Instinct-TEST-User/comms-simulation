"""Tests for text coding, source metrics, and Unicode preservation."""

import unittest
from math import log2

from infotheory.prefix import PrefixDecodeError, PrefixLimits, validate_prefix_codebook
from infotheory.text_codec import (
    build_shannon_codebook,
    build_shannon_fano_codebook,
    decode_text,
    decode_utf8,
    encode_text,
    round_trip_text,
    symbol_frequencies,
    symbol_probabilities,
)


ALGORITHMS = ("shannon-fano", "huffman", "shannon")


class ShannonFanoTests(unittest.TestCase):
    def test_splits_by_total_frequency(self):
        # The first symbol alone weighs as much as the four others combined.
        frequencies = {"a": 8, "b": 2, "c": 2, "d": 2, "e": 2}
        codebook = build_shannon_fano_codebook(frequencies)
        self.assertEqual(codebook, {"a": "0", "b": "100", "c": "101", "d": "110", "e": "111"})
        validate_prefix_codebook(codebook)

    def test_chooses_earliest_split_on_tie(self):
        # Either 4 vs 6 or 6 vs 4 has the same frequency difference.
        frequencies = {"d": 2, "a": 4, "c": 2, "b": 2}
        expected = {"a": "0", "b": "10", "c": "110", "d": "111"}
        self.assertEqual(build_shannon_fano_codebook(frequencies), expected)
        self.assertEqual(build_shannon_fano_codebook(dict(reversed(frequencies.items()))), expected)

    def test_can_split_just_above_midpoint(self):
        frequencies = {"a": 4, "b": 4, "c": 3, "d": 2}
        self.assertEqual(
            build_shannon_fano_codebook(frequencies),
            {"a": "00", "b": "01", "c": "10", "d": "11"},
        )

    def test_rejects_invalid_frequencies(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                build_shannon_fano_codebook({"a": count})


class TextCodecTests(unittest.TestCase):
    def test_encoder_rejects_codebooks_outside_receiver_limits_for_both_algorithms(self):
        restricted = (
            (PrefixLimits(max_symbols=2), "2 symbols"),
            (PrefixLimits(max_codeword_bits=1), "1 bits"),
            (PrefixLimits(max_trie_nodes=5), "5 nodes"),
        )
        for algorithm in ALGORITHMS:
            encoded = encode_text("abc", algorithm)
            for limits, message in restricted:
                with self.subTest(algorithm=algorithm, limits=limits):
                    with self.assertRaisesRegex(ValueError, message):
                        encode_text("abc", algorithm, prefix_limits=limits)
                    with self.assertRaisesRegex(ValueError, message):
                        decode_text(encoded.encoded_bits, encoded.codebook, 3, prefix_limits=limits)

    def test_both_algorithms_round_trip_at_custom_prefix_limits(self):
        limits = PrefixLimits(max_symbols=3, max_codeword_bits=2, max_trie_nodes=6)
        for algorithm in ("shannon-fano", "huffman"):
            with self.subTest(algorithm=algorithm):
                self.assertEqual(round_trip_text("abc", algorithm, prefix_limits=limits).decoded_text, "abc")
        # The Shannon code for three equal symbols needs more trie nodes than
        # the balanced codes, so it gets its own limit and is rejected below it.
        shannon_limits = PrefixLimits(max_symbols=3, max_codeword_bits=2, max_trie_nodes=8)
        self.assertEqual(round_trip_text("abc", "shannon", prefix_limits=shannon_limits).decoded_text, "abc")
        with self.assertRaises(PrefixDecodeError):
            round_trip_text("abc", "shannon", prefix_limits=limits)

    def test_frequencies_and_probabilities(self):
        frequencies = symbol_frequencies("a\u0628\u0628\n")
        self.assertEqual(frequencies, {"a": 1, "\u0628": 2, "\n": 1})
        self.assertEqual(symbol_probabilities(frequencies), {"a": 0.25, "\u0628": 0.5, "\n": 0.25})
        self.assertEqual(symbol_probabilities({}), {})
        with self.assertRaises(ValueError):
            symbol_probabilities({"a": 0})

    def test_round_trip_preserves_unicode_whitespace_and_line_endings(self):
        samples = (
            "  \t\r\n\n\r ",
            "  English\t\u0645\u0631\u062d\u0628\u064b\u0627\r\n"
            "\u00e9 e\u0301\n\ufeff\U0001f642\r ",
        )
        for algorithm in ALGORITHMS:
            for original in samples:
                with self.subTest(algorithm=algorithm, original=original):
                    result = round_trip_text(original, algorithm)
                    self.assertEqual(result.decoded_text, original)
                    self.assertEqual(result.encoding.symbol_count, len(original))
                    self.assertEqual(result.encoding.statistics.utf8_size_bytes, len(original.encode("utf-8")))
                    validate_prefix_codebook(result.encoding.codebook)

    def test_equal_frequencies_are_order_independent_for_unicode(self):
        original = "\u0628AB\u0627"
        expected = {"A": "00", "B": "01", "\u0627": "10", "\u0628": "11"}
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                self.assertEqual(encode_text(original, algorithm).codebook, expected)
                self.assertEqual(encode_text(original[::-1], algorithm).codebook, expected)

    def test_empty_text_has_no_coding_metrics(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                result = round_trip_text("", algorithm)
                encoding = result.encoding
                statistics = encoding.statistics
                self.assertEqual(result.decoded_text, "")
                self.assertEqual((encoding.codebook, encoding.encoded_bits, encoding.symbol_count), ({}, "", 0))
                self.assertEqual((statistics.frequencies, statistics.probabilities), ({}, {}))
                self.assertEqual((statistics.utf8_size_bytes, statistics.payload_size_bits), (0, 0))
                self.assertIsNone(statistics.entropy)
                self.assertIsNone(statistics.average_code_length)
                self.assertIsNone(statistics.efficiency)

    def test_singleton_text_has_one_bit_per_code_point(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                result = round_trip_text("\u0628" * 3, algorithm)
                encoding = result.encoding
                statistics = encoding.statistics
                self.assertEqual(result.decoded_text, "\u0628" * 3)
                self.assertEqual(encoding.codebook, {"\u0628": "0"})
                self.assertEqual(encoding.encoded_bits, "000")
                self.assertEqual(statistics.entropy, 0.0)
                self.assertEqual(statistics.average_code_length, 1.0)
                self.assertEqual(statistics.efficiency, 0.0)
                self.assertEqual((statistics.utf8_size_bytes, statistics.payload_size_bits), (6, 3))

    def test_calculates_entropy_average_length_and_efficiency(self):
        original = "AAAABBC"
        probabilities = (4 / 7, 2 / 7, 1 / 7)
        entropy = -sum(p * log2(p) for p in probabilities)
        # Shannon-Fano and Huffman both reach 1, 2, 2 bits here. The Shannon
        # code rounds the last length up to 3, so its payload is 11 bits.
        lengths = {"shannon-fano": (1, 2, 2), "huffman": (1, 2, 2), "shannon": (1, 2, 3)}
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                encoding = encode_text(original, algorithm)
                statistics = encoding.statistics
                first, second, third = lengths[algorithm]
                average_length = (4 * first + 2 * second + third) / 7
                self.assertEqual(statistics.probabilities, dict(zip("ABC", probabilities)))
                self.assertAlmostEqual(statistics.entropy, entropy)
                self.assertAlmostEqual(statistics.average_code_length, average_length)
                self.assertAlmostEqual(statistics.efficiency, entropy / average_length)
                self.assertEqual(statistics.payload_size_bits, 4 * first + 2 * second + third)
                self.assertEqual(statistics.payload_size_bits, len(encoding.encoded_bits))

    def test_decodes_with_received_inputs_only(self):
        self.assertEqual(decode_text("01011", {"a": "0", "b": "10", "\n": "11"}, 3), "ab\n")

    def test_rejects_high_and_low_surrogates_in_text_codebook(self):
        for code_point in (0xD800, 0xDBFF, 0xDC00, 0xDFFF):
            for bits in ("0", "1"):
                with self.subTest(code_point=hex(code_point), bits=bits):
                    with self.assertRaisesRegex(ValueError, "Unicode surrogates"):
                        decode_text(bits, {"A": "0", chr(code_point): "1"}, 1)

    def test_accepts_scalar_values_next_to_surrogate_range(self):
        original = "A\u0628\ud7ff\ue000\U0001f642"
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                self.assertEqual(round_trip_text(original, algorithm).decoded_text, original)

    def test_rejects_malformed_received_inputs(self):
        cases = (
            ("0", {"aa": "0"}, 1), ("0", {1: "0"}, 1),
            ("1", {"a": "1"}, 1), ("", {"a": "0"}, 0),
            ("00", {"a": "0", "b": "01"}, 2),
            ("0x", {"a": "0"}, 2), ("01", {"a": "0", "b": "10"}, 2),
            ("00", {"a": "0"}, 1), ("0", {"a": "0"}, 2),
            ("", {}, None), ("", {}, -1), ("", {}, False),
        )
        for bits, codebook, count in cases:
            with self.subTest(bits=bits, codebook=codebook, count=count), self.assertRaises(ValueError):
                decode_text(bits, codebook, count)

    def test_rejects_unknown_algorithm(self):
        with self.assertRaisesRegex(ValueError, "Unknown text coding algorithm"):
            encode_text("abc", "unknown")


class Utf8Tests(unittest.TestCase):
    def test_decodes_with_or_without_bom(self):
        original = "\u0627\r\n e\u0301\t"
        self.assertEqual(decode_utf8(original.encode("utf-8")), original)
        self.assertEqual(decode_utf8(original.encode("utf-8-sig")), original)
        self.assertEqual(decode_utf8("\ufeff".encode("utf-8-sig")), "\ufeff")

    def test_rejects_invalid_utf8(self):
        for data in (b"\xff", b"\xef\xbb\xbf\xc3", b"\xed\xa0\x80"):
            with self.subTest(data=data), self.assertRaises(UnicodeDecodeError):
                decode_utf8(data)


class ShannonTests(unittest.TestCase):
    def test_length_is_smallest_that_reaches_the_probability(self):
        frequencies = {"a": 8, "b": 4, "c": 2, "d": 1, "e": 1}
        total = sum(frequencies.values())
        codebook = build_shannon_codebook(frequencies)
        for symbol, count in frequencies.items():
            length = len(codebook[symbol])
            self.assertGreaterEqual(count << length, total)
            self.assertLess(count << (length - 1), total)
        validate_prefix_codebook(codebook)

    def test_matches_the_hand_computed_code(self):
        # Probabilities 1/2, 1/4, 1/8, 1/8 give lengths 1, 2, 3, 3 and the
        # codewords are the binary expansions of 0, 1/2, 3/4 and 7/8.
        codebook = build_shannon_codebook({"a": 4, "b": 2, "c": 1, "d": 1})
        self.assertEqual(codebook, {"a": "0", "b": "10", "c": "110", "d": "111"})
        validate_prefix_codebook(codebook)

    def test_prefix_free_with_equal_frequencies(self):
        codebook = build_shannon_codebook({"a": 3, "b": 3, "c": 3, "d": 1})
        validate_prefix_codebook(codebook)

    def test_single_symbol_uses_one_bit_and_round_trips(self):
        encoding = encode_text("aaaa", "shannon")
        self.assertEqual(encoding.codebook, {"a": "0"})
        self.assertEqual(encoding.encoded_bits, "0000")
        self.assertEqual(decode_text(encoding.encoded_bits, encoding.codebook, 4), "aaaa")

    def test_empty_text(self):
        self.assertEqual(build_shannon_codebook({}), {})
        self.assertEqual(encode_text("", "shannon").encoded_bits, "")

    def test_arabic_and_english_message_round_trips(self):
        message = "هندسة الاتصالات Information Theory 2026 - Hamming (7,4) demo"
        self.assertEqual(round_trip_text(message, "shannon").decoded_text, message)

    def test_average_length_is_at_least_entropy(self):
        statistics = encode_text("abracadabra abracadabra", "shannon").statistics
        self.assertGreaterEqual(statistics.average_code_length, statistics.entropy)

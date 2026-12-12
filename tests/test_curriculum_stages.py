"""The lecture-facing stages: Shannon-Fano splits, the Huffman tree, Hamming circles.

Every case here is checked against the numbers printed on the course slides, so
the dashboard's tables and drawings are pinned to the curriculum rather than to
whatever the code happens to produce.
"""

import unittest
from collections import Counter

import numpy as np

from infotheory import image_codec
from views import html as H
from infotheory.hamming import (
    CIRCLE_POSITIONS,
    REGION_BY_POSITION,
    REGIONS,
    block_layout,
    block_regions,
    circle_parity,
    decode_block,
    decode_block_extended,
    encode_block,
    encode_block_extended,
    flip_bits,
    locate_region,
)
from infotheory.prefix import build_huffman_codebook, build_huffman_tree, codebook_from_tree, merge_order
from infotheory.text_codec import (
    build_shannon_fano_codebook,
    encode_text,
    self_information,
    shannon_fano_tree,
)

LECTURE_FREQUENCIES = dict(zip(
    ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"], [27, 20, 17, 16, 6, 6, 4, 4]))


class ShannonFanoTreeTests(unittest.TestCase):
    """The split method: sort, then divide each group at its closest totals."""

    def test_lecture_table_codewords(self):
        tree = shannon_fano_tree(LECTURE_FREQUENCIES)
        self.assertEqual(tree.symbols, ("m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"))
        self.assertEqual(tree.level_count, 4)
        words = tree.codewords()
        self.assertEqual(words, {"m1": "00", "m2": "01", "m3": "100", "m4": "101",
                                 "m5": "1100", "m6": "1101", "m7": "1110", "m8": "1111"})

    def test_lecture_split_order(self):
        tree = shannon_fano_tree(LECTURE_FREQUENCIES)
        self.assertEqual(
            [(step.number, step.depth, step.symbols, step.upper_symbols, step.lower_symbols,
              step.upper_weight, step.lower_weight) for step in tree.splits],
            [(1, 1, ("m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"),
              ("m1", "m2"), ("m3", "m4", "m5", "m6", "m7", "m8"), 47, 53),
             (2, 2, ("m1", "m2"), ("m1",), ("m2",), 27, 20),
             (3, 2, ("m3", "m4", "m5", "m6", "m7", "m8"),
              ("m3", "m4"), ("m5", "m6", "m7", "m8"), 33, 20),
             (4, 3, ("m3", "m4"), ("m3",), ("m4",), 17, 16),
             (5, 3, ("m5", "m6", "m7", "m8"), ("m5", "m6"), ("m7", "m8"), 12, 8),
             (6, 4, ("m5", "m6"), ("m5",), ("m6",), 6, 6),
             (7, 4, ("m7", "m8"), ("m7",), ("m8",), 4, 4)])

    def test_every_division_keeps_the_symbol_order_and_its_totals(self):
        tree = shannon_fano_tree(LECTURE_FREQUENCIES)
        for step in tree.splits:
            with self.subTest(step=step.number):
                self.assertEqual(step.upper_symbols + step.lower_symbols, step.symbols)
                self.assertEqual(step.upper_symbols, tuple(step.symbols[:len(step.upper_symbols)]))
                self.assertEqual(step.weight, sum(LECTURE_FREQUENCIES[s] for s in step.symbols))
                self.assertEqual(step.upper_weight, sum(LECTURE_FREQUENCIES[s] for s in step.upper_symbols))
                self.assertEqual(step.lower_weight, sum(LECTURE_FREQUENCIES[s] for s in step.lower_symbols))
                self.assertGreaterEqual(min(step.upper_weight, step.lower_weight), 1)

    def test_the_split_is_the_closest_one_available(self):
        tree = shannon_fano_tree(LECTURE_FREQUENCIES)
        for step in tree.splits:
            with self.subTest(step=step.number):
                total = step.weight
                best = min(abs(total - 2 * sum(LECTURE_FREQUENCIES[s] for s in step.symbols[:cut]))
                           for cut in range(1, len(step.symbols)))
                self.assertEqual(abs(step.upper_weight - step.lower_weight), best)

    def test_lecture_group_boundaries_and_bits(self):
        tree = shannon_fano_tree(LECTURE_FREQUENCIES)
        boundaries = {level: [(group.start, group.end, group.bit) for group in tree.groups_at(level)]
                      for level in range(1, 5)}
        self.assertEqual(boundaries[1], [(0, 2, "0"), (2, 8, "1")])
        self.assertEqual(boundaries[2], [(0, 1, "0"), (1, 2, "1"), (2, 4, "0"), (4, 8, "1")])
        self.assertEqual(boundaries[3], [(2, 3, "0"), (3, 4, "1"), (4, 6, "0"), (6, 8, "1")])
        self.assertEqual(boundaries[4], [(4, 5, "0"), (5, 6, "1"), (6, 7, "0"), (7, 8, "1")])

    def test_steps_are_blank_once_a_symbol_is_resolved(self):
        tree = shannon_fano_tree(LECTURE_FREQUENCIES)
        self.assertEqual(tree.steps(0), ("0", "0"))
        self.assertEqual(tree.steps(3), ("1", "0", "1"))
        self.assertEqual(tree.steps(7), ("1", "1", "1", "1"))

    def test_tree_always_reproduces_the_codebook(self):
        texts = ["aab", "hello world", "information theory", "aaaa", "z" * 30 + "abc",
                 "".join(chr(97 + n) for n in range(20))]
        for text in texts:
            with self.subTest(text=text[:12]):
                frequencies = dict(Counter(text))
                tree = shannon_fano_tree(frequencies)
                from_steps = tree.codewords()
                self.assertEqual(from_steps, build_shannon_fano_codebook(frequencies))

    def test_single_symbol_has_no_division(self):
        tree = shannon_fano_tree({"a": 5})
        self.assertEqual((tree.symbols, tree.splits, tree.level_count), (("a",), (), 1))
        self.assertEqual(tree.codewords(), {"a": "0"})

    def test_the_split_code_is_not_the_huffman_code(self):
        # Splitting at the closest totals and merging the two smallest totals are
        # different rules. The lecture alphabet reaches the same total length by
        # both, with different codewords; the demonstration text does not.
        tree = shannon_fano_tree(LECTURE_FREQUENCIES)
        huffman = build_huffman_codebook(LECTURE_FREQUENCIES)
        self.assertNotEqual(tree.codewords(), huffman)
        self.assertEqual(sum(LECTURE_FREQUENCIES[s] * len(tree.codewords()[s])
                             for s in LECTURE_FREQUENCIES), 273)
        self.assertEqual(sum(LECTURE_FREQUENCIES[s] * len(huffman[s])
                             for s in LECTURE_FREQUENCIES), 273)
        demo = {"A": 2, "B": 2, "C": 2, "D": 2, "E": 5}
        split = shannon_fano_tree(demo).codewords()
        merged = build_huffman_codebook(demo)
        self.assertEqual(sum(demo[s] * len(split[s]) for s in demo), 30)
        self.assertEqual(sum(demo[s] * len(merged[s]) for s in demo), 29)

    def test_self_information_matches_the_slide(self):
        self.assertAlmostEqual(self_information(0.27), 1.8889, places=3)
        self.assertAlmostEqual(self_information(0.04), 4.6439, places=3)
        self.assertIsNone(self_information(0))


class HuffmanTreeTests(unittest.TestCase):
    def test_lecture_tree_codewords(self):
        frequencies = {"a0": 50, "a1": 30, "a2": 15, "a3": 5}
        root = build_huffman_tree(frequencies)
        self.assertEqual(codebook_from_tree(root), {"a0": "1", "a1": "00", "a2": "010", "a3": "011"})
        self.assertEqual(root.weight, 100)
        self.assertEqual([node.weight for node in merge_order(root)], [20, 50, 100])

    def test_lecture_seven_symbol_tree(self):
        frequencies = {"x1": 350, "x2": 300, "x3": 200, "x4": 100, "x5": 40, "x6": 5, "x7": 5}
        codes = codebook_from_tree(build_huffman_tree(frequencies))
        self.assertEqual(codes, {"x1": "00", "x2": "01", "x3": "10", "x4": "110",
                                 "x5": "1110", "x6": "11110", "x7": "11111"})

    def test_tree_and_codebook_agree_on_ties_and_random_counts(self):
        rng = np.random.default_rng(7)
        for trial in range(40):
            size = int(rng.integers(1, 12))
            counts = rng.integers(1, 6, size=size)
            frequencies = {f"s{index}": int(count) for index, count in enumerate(counts)}
            with self.subTest(trial=trial):
                self.assertEqual(codebook_from_tree(build_huffman_tree(frequencies)),
                                 build_huffman_codebook(frequencies))

    def test_larger_subtree_takes_the_zero_edge(self):
        root = build_huffman_tree({"big": 9, "small": 1})
        self.assertEqual(codebook_from_tree(root), {"big": "0", "small": "1"})
        self.assertEqual(root.zero.symbol, "big")

    def test_empty_and_single_symbol(self):
        self.assertIsNone(build_huffman_tree({}))
        root = build_huffman_tree({"only": 3})
        self.assertTrue(root.is_leaf)
        self.assertEqual(codebook_from_tree(root), {"only": "0"})

    def test_every_leaf_weight_sums_to_the_total(self):
        frequencies = dict(Counter("information theory shows how a message survives"))
        root = build_huffman_tree(frequencies)
        self.assertEqual(root.weight, sum(frequencies.values()))
        self.assertEqual(sum(1 for _ in root.leaves()), len(frequencies))


class HammingCircleTests(unittest.TestCase):
    def test_region_table_covers_the_seven_positions_once(self):
        self.assertEqual([region.position for region in REGIONS], list(range(1, 8)))
        self.assertEqual(sorted(region.key for region in REGIONS),
                         sorted({region.key for region in REGIONS}))
        for position, region in REGION_BY_POSITION.items():
            self.assertIn(position, [p for circle in region.circles for p in CIRCLE_POSITIONS[circle]])

    def test_layout_places_the_codeword_bits(self):
        codeword = encode_block("0011")
        layout = block_layout(codeword)
        self.assertEqual(layout.codeword, codeword)
        for region in REGIONS:
            self.assertEqual(layout.values[region.key], int(codeword[region.position - 1]))

    def test_every_valid_codeword_has_three_even_circles(self):
        for data in ("0000", "0011", "1011", "1111"):
            with self.subTest(data=data):
                layout = block_layout(encode_block(data))
                self.assertEqual(layout.parities, {"red": 0, "green": 0, "blue": 0})
                self.assertIsNone(layout.flagged_region)

    def test_parity_bits_are_the_bits_the_encoder_added(self):
        layout = block_layout(encode_block("0011"))
        codeword = layout.codeword
        self.assertEqual(layout.parity_bits,
                         {"red": int(codeword[0]), "green": int(codeword[1]), "blue": int(codeword[3])})

    def test_every_single_bit_error_points_at_its_own_region(self):
        for data in ("0000", "1011"):
            codeword = encode_block(data)
            for region in REGIONS:
                position = region.position
                flipped = codeword[:position - 1] + str(1 - int(codeword[position - 1])) + codeword[position:]
                with self.subTest(data=data, region=region.key):
                    layout = block_layout(flipped)
                    self.assertEqual(layout.odd_circles, region.circles)
                    self.assertEqual(layout.flagged_region, region)
                    self.assertEqual(locate_region(flipped), region)

    def test_regions_split_data_and_parity_bits(self):
        roles = {region.label: region.role for region in REGIONS}
        self.assertEqual(roles, {"p1": "parity", "p2": "parity", "p4": "parity",
                                 "d1": "data", "d2": "data", "d3": "data", "d4": "data"})
        self.assertEqual({region.key for region in REGIONS if region.is_parity},
                         {"red", "green", "blue"})

    def test_circle_parity_counts_the_bits_inside_one_circle(self):
        codeword = encode_block("0110")
        for circle in CIRCLE_POSITIONS:
            with self.subTest(circle=circle):
                total = sum(int(codeword[position - 1]) for position in CIRCLE_POSITIONS[circle])
                self.assertEqual(circle_parity(codeword, circle), total % 2)

    def test_regions_report_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            block_regions("010101")
        with self.assertRaises(ValueError):
            circle_parity("0101010", "mauve")


class ImageTraceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.rgb = rng.integers(0, 256, size=(19, 21, 3), dtype=np.uint8)
        self.image = image_codec.encode_image(self.rgb, quality=60)

    def test_forward_trace_matches_inspect_block(self):
        trace = self.image.block_trace(0, 1, 1)
        stages = self.image.inspect_block(0, 1, 1)
        np.testing.assert_array_equal(trace.quantized, stages["quantized"])
        np.testing.assert_array_equal(trace.shifted, stages["shifted"])
        self.assertEqual(trace.bits, stages["bits"])
        self.assertEqual(trace.dc_difference, trace.dc - trace.previous_dc)
        self.assertEqual(trace.zigzag[0], trace.dc)

    def test_previous_dc_follows_transmission_order(self):
        self.assertEqual(self.image.previous_dc(0, 0, 0), 0)
        self.assertEqual(self.image.previous_dc(0, 0, 1), int(self.image.quantized_block(0, 0, 0)[0, 0]))
        # A new block row continues from the last block of the row above.
        self.assertEqual(self.image.previous_dc(0, 1, 0),
                         int(self.image.quantized_block(0, 0, 2)[0, 0]))

    def test_clean_payload_replays_every_decode_stage(self):
        trace = image_codec.decode_grid_trace(self.image.payload_bits, self.image.metadata, 1, 1)
        self.assertEqual((trace.decoded_blocks, trace.damaged_blocks), (3 * 3 * 3, 0))
        self.assertIsNone(trace.note)
        for component in range(3):
            stages = self.image.inspect_block(component, 1, 1)
            block = trace.block(component)
            np.testing.assert_array_equal(block.quantized, stages["quantized"])
            np.testing.assert_array_equal(block.dequantized, stages["dequantized"])
            np.testing.assert_allclose(block.level_shifted, stages["reconstructed"], atol=1e-9)
            self.assertEqual(block.pairs, tuple(map(tuple, stages["runs"])))
            self.assertEqual(block.dc, stages["dc"])
        decoded = image_codec.decode_image(self.image.frame_bytes)
        np.testing.assert_array_equal(trace.rgb, decoded.rgb[8:16, 8:16])

    def test_damaged_payload_still_reports_the_first_blocks(self):
        damaged = self.image.payload_bits[:-6]
        trace = image_codec.decode_grid_trace(damaged, self.image.metadata, 0, 0)
        self.assertEqual(trace.damaged_blocks, 1)
        self.assertIsNotNone(trace.note)

    def test_rejects_a_block_outside_the_grid(self):
        with self.assertRaises(ValueError):
            image_codec.decode_grid_trace(self.image.payload_bits, self.image.metadata, 5, 0)


class TextEncodingTraceTests(unittest.TestCase):
    def test_encoded_text_matches_its_tree(self):
        text = "information theory shows how a message survives"
        encoding = encode_text(text, "shannon-fano")
        tree = shannon_fano_tree(encoding.statistics.frequencies)
        from_steps = tree.codewords()
        self.assertEqual(from_steps, encoding.codebook)
        huffman = encode_text(text, "huffman")
        self.assertEqual(codebook_from_tree(build_huffman_tree(huffman.statistics.frequencies)),
                         huffman.codebook)


class ExtendedHammingTests(unittest.TestCase):
    """The (8,4) code: one overall parity bit separates one error from two."""

    DATA = ("0000", "0001", "1010", "1111")

    def test_extra_bit_makes_every_word_even(self):
        for data in self.DATA:
            seven = encode_block(data)
            eight = encode_block_extended(data)
            self.assertEqual(len(eight), 8)
            self.assertEqual(eight[:7], seven)
            self.assertEqual(eight.count("1") % 2, 0)
            self.assertEqual(int(eight[7]), seven.count("1") % 2)

    def test_no_error_is_reported_as_clean(self):
        for data in self.DATA:
            eight = encode_block_extended(data)
            diagnostic = decode_block_extended(eight)
            self.assertEqual(diagnostic.verdict, "none")
            self.assertFalse(diagnostic.error_detected)
            self.assertFalse(diagnostic.corrected)
            self.assertEqual(diagnostic.data_bits, data)

    def test_every_single_error_is_corrected(self):
        for data in self.DATA:
            eight = encode_block_extended(data)
            for position in range(1, 9):
                with self.subTest(data=data, position=position):
                    diagnostic = decode_block_extended(flip_bits(eight, (position,)))
                    self.assertEqual(diagnostic.verdict,
                                     "single" if position < 8 else "parity")
                    self.assertTrue(diagnostic.corrected)
                    self.assertEqual(diagnostic.corrected_position, position)
                    self.assertEqual(diagnostic.corrected_codeword, eight)
                    self.assertEqual(diagnostic.data_bits, data)

    def test_every_two_error_block_is_detected_and_left_alone(self):
        for data in self.DATA:
            eight = encode_block_extended(data)
            for first in range(1, 9):
                for second in range(first + 1, 9):
                    with self.subTest(data=data, positions=(first, second)):
                        received = flip_bits(eight, (first, second))
                        diagnostic = decode_block_extended(received)
                        self.assertEqual(diagnostic.verdict, "double")
                        self.assertTrue(diagnostic.error_detected)
                        self.assertFalse(diagnostic.corrected)
                        self.assertIsNone(diagnostic.corrected_position)
                        self.assertEqual(diagnostic.corrected_codeword, received)
                        self.assertEqual(diagnostic.overall_parity, 0)

    def test_two_errors_would_fool_the_seven_bit_receiver(self):
        """The (7,4) decoder flips a third bit, which is why (8,4) exists."""
        eight = encode_block_extended("1010")
        received = flip_bits(eight, (3, 5))
        seven = decode_block(received[:7])
        self.assertEqual(seven.syndrome, 6)
        self.assertNotEqual(seven.data_bits, "1010")
        self.assertNotEqual(seven.corrected_codeword, received[:7])

    def test_flip_bits_rejects_positions_outside_the_word(self):
        with self.assertRaises(ValueError):
            flip_bits("1010", (5,))


class TableAlignmentTests(unittest.TestCase):
    """Every header carries the class of the cells below it, so it sits over them."""

    @staticmethod
    def _header_classes(markup: str) -> list[str]:
        import re

        found = []
        for match in re.finditer(r"<th(?=[\s>])([^>]*)>", markup):
            attribute = re.search(r'class="([^"]*)"', match.group(1))
            found.append(attribute.group(1) if attribute else "")
        return found

    def test_frequency_table_headers_match_their_columns(self):
        rows = [(1, "a", 3, 0.6, 0.74, "0"), (2, "b", 2, 0.4, 1.32, "1")]
        markup = H.frequency_table(rows)
        self.assertEqual(self._header_classes(markup), ["num", "", "num", "num", "num", ""])

    def test_shannon_fano_headers_put_numbers_over_numbers(self):
        from infotheory.text_codec import shannon_fano_tree

        counts = {"m1": 27, "m2": 20, "m3": 17, "m4": 16, "m5": 6, "m6": 6, "m7": 4, "m8": 4}
        markup = H.shannon_fano_table(shannon_fano_tree(counts), counts, sum(counts.values()))
        classes = self._header_classes(markup)
        self.assertEqual(classes[:4], ["num", "num", "", "num"])
        self.assertEqual(classes[4], "")            # the "Coding Steps" span
        self.assertTrue(all(name == "" for name in classes[5:-1]))  # step numbers, centred
        self.assertEqual(classes[-1], "")           # Codeword

    def test_huffman_and_run_tables_align_their_numbers(self):
        from infotheory.prefix import build_huffman_tree

        counts = {"a": 3, "b": 2, "c": 1}
        markup = H.huffman_code_table(build_huffman_tree(counts), counts, 6)
        self.assertEqual(self._header_classes(markup), ["", "num", "", "num"])
        runs = H.pairs_table([(1, -25), (2, -1)], ["001", "11"])
        self.assertEqual(self._header_classes(runs), ["num", "num", "num", "", "num"])

    def test_data_table_leaves_alignment_to_the_stylesheet(self):
        markup = H.data_table(
            ["Case", "Word", "Syndrome", "Verdict", "Data out"],
            [["no error", ("1011010", "code"), ("0", "num"), ("no error", "ok"),
              ("1010", "code")]])
        # No column is pushed to one side: heading and values share the centre.
        self.assertEqual(self._header_classes(markup), ["", "", "", "", ""])

    def test_every_table_centres_its_numbers(self):
        from pathlib import Path

        sheet = Path("theme.py").read_text()
        self.assertIn("table.sf td.num, table.freq td.num {text-align: center; "
                      "font-variant-numeric: tabular-nums;}", sheet)
        self.assertIn("table.sf th.num, table.freq th.num {text-align: center;}", sheet)
        self.assertNotIn("table.sf td.num, table.freq td.num {text-align: right", sheet)
        self.assertNotIn("table.sf th.num, table.freq th.num {text-align: right", sheet)

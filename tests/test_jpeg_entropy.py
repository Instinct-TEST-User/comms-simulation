"""JPEG baseline entropy coding: RUN/SIZE symbols, amplitude bits, and the standard tables."""

import unittest

import numpy as np

from infotheory import jpeg_entropy as J
from infotheory.image_codec import (dequantize, encode_image, grid_from_zigzag,
                                    quantization_tables)


def _block(dc=0, **coefficients):
    """A 64-value zigzag sequence with the given positions set."""
    values = [0] * 64
    values[0] = dc
    for position, value in coefficients.items():
        values[int(position[1:])] = value
    return values


class StandardTableTests(unittest.TestCase):
    def test_the_tables_hold_the_documented_codes(self):
        # These are the codes every baseline JPEG file uses (T.81 Annex K).
        self.assertEqual(J.DC_LUMINANCE.codes[0], "00")
        self.assertEqual(J.DC_LUMINANCE.codes[1], "010")
        self.assertEqual(J.DC_LUMINANCE.codes[11], "111111110")
        self.assertEqual(J.AC_LUMINANCE.codes[J.EOB], "1010")
        self.assertEqual(J.AC_LUMINANCE.codes[J.ZRL], "11111111001")
        self.assertEqual(J.AC_LUMINANCE.codes[0x01], "00")
        self.assertEqual(J.AC_LUMINANCE.codes[0x02], "01")
        self.assertEqual(J.DC_CHROMINANCE.codes[0], "00")
        self.assertEqual(J.AC_CHROMINANCE.codes[J.EOB], "00")
        self.assertEqual(J.AC_CHROMINANCE.codes[J.ZRL], "1111111010")

    def test_every_table_is_complete_and_prefix_free(self):
        for table in J.TABLES:
            with self.subTest(table=table.name):
                self.assertEqual(sum(table.bits), len(table.values))
                self.assertEqual(len(set(table.codes.values())), len(table.values))
                words = sorted(table.codes.values(), key=len)
                for index, word in enumerate(words):
                    for other in words[index + 1:]:
                        self.assertFalse(other.startswith(word), f"{word} prefixes {other}")

    def test_luminance_and_chrominance_tables_differ(self):
        self.assertNotEqual(J.DC_LUMINANCE.codes[1], J.DC_CHROMINANCE.codes[1])
        self.assertEqual(J.tables_for(0), (J.DC_LUMINANCE, J.AC_LUMINANCE))
        self.assertEqual(J.tables_for(1), (J.DC_CHROMINANCE, J.AC_CHROMINANCE))
        self.assertEqual(J.tables_for(2), (J.DC_CHROMINANCE, J.AC_CHROMINANCE))


class AmplitudeTests(unittest.TestCase):
    def test_size_is_the_number_of_bits_the_value_needs(self):
        self.assertEqual([J.magnitude_category(v) for v in (0, 1, -1, 2, -2, 3, 5, -5, 255, -255)],
                         [0, 1, 1, 2, 2, 2, 3, 3, 8, 8])

    def test_positive_values_are_plain_binary_and_negative_ones_complemented(self):
        self.assertEqual(J.amplitude_bits(5), "101")
        self.assertEqual(J.amplitude_bits(-2), "01")
        self.assertEqual(J.amplitude_bits(1), "1")
        self.assertEqual(J.amplitude_bits(-1), "0")
        self.assertEqual(J.amplitude_bits(0), "")

    def test_amplitude_bits_come_back_as_the_same_value(self):
        for size in range(1, 11):
            for value in range(-(1 << size) + 1, 1 << size):
                if J.magnitude_category(value) != size:
                    continue
                with self.subTest(value=value):
                    self.assertEqual(J.amplitude_value(J.amplitude_bits(value)), value)


class RunLengthTests(unittest.TestCase):
    def test_the_worked_example_from_the_specification(self):
        # AC sequence 0, 0, 0, +5, 0, 0, -2, then zeros: (3,3) 101, (2,2) 01, EOB.
        block = _block(0, p1=0, p2=0, p3=0, p4=5, p5=0, p6=0, p7=-2)
        coded = J.encode_block(block)
        self.assertEqual([(event.label, event.amplitude) for event in coded.events],
                         [("(3, 3)", "101"), ("(2, 2)", "01"), ("EOB", "")])

    def test_a_block_of_zeros_is_the_dc_and_one_eob(self):
        coded = J.encode_block(_block(0))
        self.assertEqual([event.label for event in coded.events], ["EOB"])
        self.assertEqual(coded.dc_size, 0)

    def test_sixteen_trailing_zeros_need_no_zrl(self):
        block = _block(0, p1=1)
        coded = J.encode_block(block)
        self.assertEqual([event.label for event in coded.events], ["(0, 1)", "EOB"])

    def test_runs_longer_than_fifteen_zeros_use_zrl(self):
        block = _block(10, p20=3)
        coded = J.encode_block(block)
        self.assertEqual([(event.label, event.run, event.size) for event in coded.events],
                         [("ZRL", 15, 0), ("(3, 2)", 3, 2), ("EOB", 0, 0)])

    def test_forty_two_zeros_need_three_zrl_symbols(self):
        block = _block(1, p63=-1)
        coded = J.encode_block(block)
        self.assertEqual([event.label for event in coded.events],
                         ["ZRL", "ZRL", "ZRL", "(14, 1)"])

    def test_negative_coefficients_round_trip(self):
        block = _block(-7, p1=-1, p2=0, p3=-63, p4=63)
        decoded, position = J.decode_block(J.encode_block(block).bits)
        self.assertEqual(decoded.zigzag, tuple(block))
        self.assertEqual(position, len(J.encode_block(block).bits))


class DifferentialTests(unittest.TestCase):
    def test_each_block_sends_the_difference_against_the_block_before(self):
        first = _block(40, p1=1)
        second = _block(90, p1=1)
        coded = J.encode_component([first, second], component=0)
        self.assertEqual([block.dc_difference for block in coded.blocks], [40, 50])
        self.assertEqual([block.previous_dc for block in coded.blocks], [0, 40])

    def test_a_component_round_trips_exactly(self):
        blocks = [_block(dc, p1=index, p2=-index) for index, dc in enumerate((0, 3, -9, 12, 200))]
        coded = J.encode_component(blocks, component=0)
        decoded = J.decode_component(coded.bits, len(blocks), component=0)
        self.assertEqual([block.zigzag for block in decoded], [tuple(block) for block in blocks])

    def test_a_truncated_stream_is_rejected(self):
        coded = J.encode_component([_block(5, p1=2)], component=0)
        with self.assertRaises(J.EntropyCodingError):
            J.decode_component(coded.bits[:-1], 1, component=0)

    def test_leftover_bits_are_rejected(self):
        coded = J.encode_component([_block(5, p1=2)], component=0)
        with self.assertRaises(J.EntropyCodingError):
            J.decode_component(coded.bits + "0", 1, component=0)


class ImageCoefficientTests(unittest.TestCase):
    """The real quantised coefficients of a real image, at every quality."""

    RGB = np.zeros((24, 32, 3), dtype=np.uint8)

    def setUp(self):
        self.RGB[:, :, 0] = np.arange(32, dtype=np.uint8) * 8
        self.RGB[:, :, 1] = np.arange(24, dtype=np.uint8)[:, None] * 10
        self.RGB[4:12, 6:20, 2] = 220

    def _zigzag(self, encoded, component, rows, columns):
        return list(J.zigzag_blocks([encoded.quantized_block(component, row, column)
                                     for row in range(rows) for column in range(columns)]))

    def test_every_component_round_trips_at_every_quality(self):
        rows, columns = (24 + 7) // 8, (32 + 7) // 8
        for quality in (1, 25, 50, 75, 100):
            encoded = encode_image(self.RGB, quality)
            for component in range(3):
                with self.subTest(quality=quality, component=component):
                    blocks = self._zigzag(encoded, component, rows, columns)
                    coded = J.encode_component(blocks, component=component)
                    decoded = J.decode_component(coded.bits, len(blocks), component=component)
                    self.assertEqual([block.zigzag for block in decoded], blocks)

    def test_the_stream_is_smaller_than_the_raw_coefficients(self):
        encoded = encode_image(self.RGB, 50)
        blocks = self._zigzag(encoded, 0, 3, 4)
        coded = J.encode_component(blocks, component=0)
        self.assertLess(len(coded.bits), len(blocks) * 64 * 8)


class SheetDecodingExampleTests(unittest.TestCase):
    """The worked example on the sheet: 11010000 00100110 10, decoded step by step."""

    BITS = "110100000010011010"

    def setUp(self):
        self.trace = J.decode_block_trace(self.BITS, component=0, previous_dc=0)

    def test_huffman_decoding_gives_the_dc_symbol_and_its_amplitude(self):
        self.assertEqual((self.trace.dc_code, self.trace.dc_size, self.trace.dc_amplitude),
                         ("110", 5, "10000"))

    def test_dc_differential_decoding(self):
        self.assertEqual((self.trace.previous_dc, self.trace.dc_difference, self.trace.dc),
                         (0, 16, 16))

    def test_ac_run_length_symbols(self):
        self.assertEqual([(step.label, step.run, step.size, step.amplitude, step.coefficient)
                          for step in self.trace.steps],
                         [("(0, 1)", 0, 1, "1", 1), ("(0, 1)", 0, 1, "1", 1),
                          ("EOB", 0, 0, "", None)])
        self.assertEqual([step.code for step in self.trace.steps], ["00", "00", "1010"])

    def test_eob_fills_the_remaining_sixty_one_positions(self):
        self.assertEqual(self.trace.steps[-1].zeros, 61)
        self.assertEqual(len(self.trace.zigzag), 64)
        self.assertEqual(self.trace.zigzag[:6], (16, 1, 1, 0, 0, 0))
        self.assertEqual(sum(1 for value in self.trace.zigzag if value), 3)
        self.assertEqual(self.trace.bit_count, 18)

    def test_reverse_zigzag_puts_the_coefficients_in_the_expected_cells(self):
        grid = grid_from_zigzag(self.trace.zigzag)
        self.assertEqual((grid[0, 0], grid[0, 1], grid[1, 0]), (16, 1, 1))
        self.assertEqual(int(np.count_nonzero(grid)), 3)

    def test_dequantisation_gives_256_11_and_12(self):
        grid = grid_from_zigzag(self.trace.zigzag)
        table = quantization_tables(50)[0]
        values = dequantize(grid, table)
        self.assertEqual((values[0, 0], values[0, 1], values[1, 0]), (256.0, 11.0, 12.0))
        self.assertEqual(int(np.count_nonzero(values)), 3)

    def test_zrl_fills_sixteen_zeros(self):
        values = [4] + [0] * 16 + [2] + [0] * 46
        block = J.encode_block(values, component=0, previous_dc=0)
        trace = J.decode_block_trace(block.bits, component=0, previous_dc=0)
        self.assertEqual(trace.zigzag, tuple(values))
        self.assertEqual([step.label for step in trace.steps], ["ZRL", "(0, 2)", "EOB"])
        self.assertEqual(trace.steps[0].zeros, 16)

    def test_the_trace_decoder_agrees_with_the_encoder_block_by_block(self):
        encoded = encode_image(np.array([[[10, 200, 30], [40, 50, 60]]] * 4, dtype=np.uint8), 50)
        for component in (0, 1):
            previous = 0
            for index, values in enumerate(J.zigzag_blocks(encoded.quantized_blocks(component))):
                if index > 5:
                    break
                block = J.encode_block(values, component=component, previous_dc=previous)
                trace = J.decode_block_trace(block.bits, component=component,
                                             previous_dc=previous)
                self.assertEqual(trace.zigzag, tuple(int(v) for v in block.zigzag))
                self.assertEqual(trace.dc, block.dc)
                self.assertEqual(trace.dc_difference, block.dc_difference)
                self.assertEqual(trace.bit_count, len(block.bits))
                previous = block.dc


if __name__ == "__main__":
    unittest.main()

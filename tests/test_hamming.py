"""Independent parity, error, and stream tests for Hamming (7,4)."""

from itertools import combinations, product
import unittest

from infotheory.frame import (
    CodecID,
    frame_bits_to_bytes,
    frame_bytes_to_bits,
    parse_frame,
    serialize_frame,
)
from infotheory.hamming import (calculate_syndrome, decode_bits, decode_bits_without_correction,
                               decode_block, encode_bits, encode_block)


def _flip(bits, *positions):
    return "".join(str(1 - int(bit)) if position in positions else bit
                   for position, bit in enumerate(bits, 1))


class HammingBlockTests(unittest.TestCase):
    def test_documented_codeword_order(self):
        self.assertEqual(encode_block("1000"), "1110000")
        self.assertEqual(encode_block("0100"), "1001100")
        self.assertEqual(encode_block("0010"), "0101010")
        self.assertEqual(encode_block("0001"), "1101001")
        self.assertEqual(encode_block("1011"), "0110011")

    def test_all_data_blocks_have_even_parity_and_decode_without_errors(self):
        parity_groups = ((1, 3, 5, 7), (2, 3, 6, 7), (4, 5, 6, 7))
        for data in map("".join, product("01", repeat=4)):
            with self.subTest(data=data):
                codeword = encode_block(data)
                self.assertEqual("".join(codeword[p - 1] for p in (3, 5, 6, 7)), data)
                for group in parity_groups:
                    self.assertEqual(sum(int(codeword[p - 1]) for p in group) % 2, 0)
                self.assertEqual(calculate_syndrome(codeword), 0)
                result = decode_block(codeword)
                self.assertEqual(result.received_block, codeword)
                self.assertEqual(result.syndrome, 0)
                self.assertFalse(result.error_indicated)
                self.assertIsNone(result.corrected_bit_position)
                self.assertEqual(result.corrected_codeword, codeword)
                self.assertEqual(result.data_bits, data)

    def test_every_single_bit_error_for_every_data_block(self):
        for data in map("".join, product("01", repeat=4)):
            codeword = encode_block(data)
            for position in range(1, 8):
                with self.subTest(data=data, position=position):
                    received = _flip(codeword, position)
                    self.assertEqual(calculate_syndrome(received), position)
                    result = decode_block(received)
                    self.assertEqual(result.received_block, received)
                    self.assertEqual(result.syndrome, position)
                    self.assertTrue(result.error_indicated)
                    self.assertEqual(result.corrected_bit_position, position)
                    self.assertEqual(result.corrected_codeword, codeword)
                    self.assertEqual(result.data_bits, data)

    def test_two_errors_can_miscorrect_to_another_valid_codeword(self):
        codeword = encode_block("0000")
        result = decode_block(_flip(codeword, 1, 2))
        self.assertEqual(result.syndrome, 3)
        self.assertEqual(result.corrected_bit_position, 3)
        self.assertEqual(result.corrected_codeword, "1110000")
        self.assertEqual(calculate_syndrome(result.corrected_codeword), 0)
        self.assertEqual(result.data_bits, "1000")

    def test_multiple_errors_can_leave_a_zero_syndrome(self):
        received = _flip(encode_block("0000"), 1, 2, 3)
        result = decode_block(received)
        self.assertEqual(result.syndrome, 0)
        self.assertFalse(result.error_indicated)
        self.assertIsNone(result.corrected_bit_position)
        self.assertEqual(result.corrected_codeword, received)
        self.assertEqual(result.data_bits, "1000")

    def test_rejects_invalid_block_sizes(self):
        for data in ("", "101", "10101"):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, "exactly 4"):
                encode_block(data)
        for operation in (decode_block, calculate_syndrome):
            # Eight-bit blocks are the extended code, so only other widths are invalid.
            for received in ("", "101010", "101010101"):
                with self.subTest(operation=operation.__name__, received=received):
                    with self.assertRaisesRegex(ValueError, "exactly 7 or 8"):
                        operation(received)

    def test_public_apis_reject_invalid_bit_values(self):
        for operation in (encode_block, encode_bits, calculate_syndrome, decode_block):
            for bits in ("01x", "01\n", "01\u0661", b"01"):
                with self.subTest(operation=operation.__name__, bits=bits):
                    with self.assertRaisesRegex(ValueError, "only 0 and 1"):
                        operation(bits)
        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            decode_bits("010101x", 4)


class HammingStreamTests(unittest.TestCase):
    def test_empty_stream(self):
        encoding = encode_bits("")
        self.assertEqual((encoding.encoded_bits, encoding.original_bit_length, encoding.padding_count), ("", 0, 0))
        result = decode_bits(encoding.encoded_bits, encoding.original_bit_length)
        self.assertEqual((result.data_bits, result.blocks, result.indicated_block_count), ("", (), 0))

    def test_all_padding_counts_preserve_data_length_and_trailing_zeros(self):
        for size in range(1, 25):
            original = "1" + "0" * (size - 1)
            blocks = (size + 3) // 4
            padding = 4 * blocks - size
            with self.subTest(size=size):
                encoding = encode_bits(original)
                self.assertEqual(encoding.original_bit_length, size)
                self.assertEqual(encoding.padding_count, padding)
                self.assertEqual(len(encoding.encoded_bits), 7 * blocks)
                decoded = decode_bits(encoding.encoded_bits, size)
                self.assertEqual(decoded.data_bits, original)
                self.assertEqual(decoded.indicated_block_count, 0)
                self.assertEqual(len(decoded.blocks), blocks)
                self.assertEqual("".join(block.data_bits for block in decoded.blocks), original + "0" * padding)

    def test_error_in_padding_position_is_reported_and_padding_is_trimmed(self):
        encoding = encode_bits("10111")
        received = _flip(encoding.encoded_bits, 14)
        result = decode_bits(received, encoding.original_bit_length)
        self.assertEqual(result.data_bits, "10111")
        self.assertEqual(result.indicated_block_count, 1)
        self.assertEqual(result.blocks[1].corrected_bit_position, 7)
        self.assertEqual(result.blocks[1].data_bits, "1000")

    def test_stream_and_diagnostics_are_deterministic(self):
        self.assertEqual(encode_bits("10110"), encode_bits("10110"))
        received = "01100111110000"
        self.assertEqual(decode_bits(received, 5), decode_bits(received, 5))

    def test_diagnostic_limit_keeps_data_and_full_indication_count(self):
        encoding = encode_bits("111100001")
        received = _flip(encoding.encoded_bits, 9, 21)
        full = decode_bits(received, encoding.original_bit_length)
        self.assertEqual(full.data_bits, "111100001")
        self.assertEqual(full.indicated_block_count, 2)
        for limit in (0, 1, 2, 4):
            with self.subTest(limit=limit):
                limited = decode_bits(received, encoding.original_bit_length, max_diagnostic_blocks=limit)
                self.assertEqual(limited.data_bits, full.data_bits)
                self.assertEqual(limited.indicated_block_count, 2)
                self.assertEqual(limited.blocks, full.blocks[:limit])

    def test_rejects_partial_extra_or_missing_blocks(self):
        with self.assertRaisesRegex(ValueError, "whole 7-bit blocks"):
            decode_bits("0" * 8, 4)
        for received, length in (("", 1), ("0" * 7, 0), ("0" * 7, 5), ("0" * 14, 4)):
            with self.subTest(received=received, length=length):
                with self.assertRaisesRegex(ValueError, "block count"):
                    decode_bits(received, length)

    def test_rejects_invalid_original_lengths_and_diagnostic_limits(self):
        for value in (-1, True, 1.0, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Original bit length"):
                    decode_bits("0" * 7, value)
                with self.assertRaisesRegex(ValueError, "Diagnostic block limit"):
                    decode_bits("0" * 7, 4, max_diagnostic_blocks=value)

    def test_complete_frame_round_trip_from_received_bits_only(self):
        def transmit():
            metadata = {"symbol_count": 3, "codebook": [["A", "0"], ["B", "1"]]}
            frame = serialize_frame(CodecID.HUFFMAN, metadata, "010")
            encoding = encode_bits(frame_bytes_to_bits(frame))
            self.assertEqual(encoding.padding_count, 0)
            return _flip(encoding.encoded_bits, 2, 10, len(encoding.encoded_bits))

        received = transmit()
        # A whole-byte frame needs no Hamming padding. Its length follows from
        # the number of seven-bit blocks in the received burst.
        decoded = decode_bits(received, 4 * (len(received) // 7))
        self.assertEqual(decoded.indicated_block_count, 3)
        frame = parse_frame(frame_bits_to_bytes(decoded.data_bits))
        self.assertEqual(frame.payload_bits, "010")
        self.assertEqual(frame.metadata, {"symbol_count": 3, "codebook": [["A", "0"], ["B", "1"]]})
        self.assertEqual(frame.crc_status, "passed")

class ExtendedHammingBlockTests(unittest.TestCase):
    """Hamming (8,4): single-error correction plus double-error detection."""

    def test_codewords_are_the_seven_bit_words_plus_overall_parity(self):
        for data in map("".join, product("01", repeat=4)):
            with self.subTest(data=data):
                codeword = encode_block(data, mode="8,4")
                self.assertEqual(len(codeword), 8)
                self.assertEqual(codeword[:7], encode_block(data))
                self.assertEqual(sum(map(int, codeword)) % 2, 0)
                self.assertEqual(decode_block(codeword).data_bits, data)
                self.assertFalse(decode_block(codeword).error_indicated)

    def test_every_single_bit_error_is_corrected(self):
        for data in map("".join, product("01", repeat=4)):
            codeword = encode_block(data, mode="8,4")
            for position in range(1, 9):
                with self.subTest(data=data, position=position):
                    received = _flip(codeword, position)
                    result = decode_block(received)
                    self.assertTrue(result.error_indicated)
                    self.assertFalse(result.detected_uncorrectable)
                    self.assertEqual(result.corrected_codeword, codeword)
                    self.assertEqual(result.corrected_bit_position, position)
                    self.assertEqual(result.data_bits, data)

    def test_every_double_error_is_detected_and_left_uncorrected(self):
        for data in map("".join, product("01", repeat=4)):
            codeword = encode_block(data, mode="8,4")
            for first, second in combinations(range(1, 9), 2):
                with self.subTest(data=data, positions=(first, second)):
                    received = _flip(codeword, first, second)
                    result = decode_block(received)
                    self.assertTrue(result.detected_uncorrectable)
                    self.assertTrue(result.error_indicated)
                    self.assertIsNone(result.corrected_bit_position)
                    self.assertEqual(result.corrected_codeword, received)

    def test_stream_round_trip_and_padding(self):
        for length in (0, 1, 4, 5, 13, 64):
            bits = "".join(str(index % 2) for index in range(length))
            encoded = encode_bits(bits, mode="8,4")
            self.assertEqual(len(encoded.encoded_bits), 8 * ((length + 3) // 4))
            decoding = decode_bits(encoded.encoded_bits, length, mode="8,4")
            self.assertEqual(decoding.data_bits, bits)
            self.assertEqual(decoding.indicated_block_count, 0)
            self.assertEqual(decoding.detected_uncorrectable_blocks, 0)
            self.assertEqual(decode_bits_without_correction(encoded.encoded_bits, length, mode="8,4"), bits)

    def test_stream_counts_detected_blocks(self):
        encoded = encode_bits("0110" * 3, mode="8,4")
        bits = list(encoded.encoded_bits)
        for index in (9, 10):
            bits[index] = "1" if bits[index] == "0" else "0"
        decoding = decode_bits("".join(bits), 12, mode="8,4")
        self.assertEqual(decoding.detected_uncorrectable_blocks, 1)
        self.assertEqual(decoding.indicated_block_count, 1)

    def test_rejects_unknown_mode_and_wrong_block_widths(self):
        with self.assertRaises(ValueError):
            encode_bits("1010", mode="6,3")
        with self.assertRaises(ValueError):
            decode_bits("0" * 7, 4, mode="8,4")
        with self.assertRaises(ValueError):
            decode_block("0" * 9)

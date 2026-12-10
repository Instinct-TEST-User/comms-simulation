"""End-to-end source, channel, and receiver tests."""

import unittest
from struct import pack
from unittest.mock import patch
from zlib import crc32

import numpy as np

from infotheory import frame, pipeline
from infotheory.awgn import simulate_awgn
from infotheory.frame import CodecID, frame_bytes_to_bits, serialize_frame
from infotheory.hamming import encode_bits
from infotheory.image_codec import encode_image


def _inject_flips(*positions, coded=()):
    """Give the real AWGN simulator samples that flip selected hard decisions.

    There is one transmission, so every position indexes the transmitted
    Hamming-coded stream. `coded` is kept as a readable alias.
    """
    flips = tuple(positions) + tuple(coded)

    def transmit(bits, eb_n0_db, **options):
        chosen = {len(bits) + index if index < 0 else index for index in flips}
        samples = (
            (-2 if bit == "0" else 2) if index in chosen else 0
            for index, bit in enumerate(bits)
        )
        return simulate_awgn(bits, eb_n0_db, noise_samples=samples, **options)

    return patch.object(pipeline, "simulate_awgn", side_effect=transmit)


class PipelineTests(unittest.TestCase):
    def test_correction_statistics_separate_one_error_from_many(self):
        """A block the code can repair and a block it cannot are counted apart."""
        text = "correction statistics"
        # One flip in codeword 0 and two flips in codeword 1 of the same stream.
        with _inject_flips(0, 8, 9):
            result = pipeline.transmit_text(text, "huffman", diagnostic_limit=4,
                                            hamming_diagnostic_limit=0)
        stats = result.correction
        self.assertEqual(result.coded.channel.error_count, 3)
        self.assertEqual(stats.blocks_with_one_error, 1)
        self.assertEqual(stats.blocks_with_multiple_errors, 1)
        self.assertGreater(stats.data_errors_before, 0)

    def test_extended_mode_counts_the_same_way(self):
        """The counters do not depend on which Hamming code the chain ran."""
        with _inject_flips(0, 9, 10):
            result = pipeline.transmit_text("extended", "huffman", hamming_mode="8,4",
                                            diagnostic_limit=2, hamming_diagnostic_limit=0)
        stats = result.correction
        self.assertEqual(result.hamming_mode, "8,4")
        self.assertEqual(stats.blocks_with_one_error, 1)
        self.assertEqual(stats.blocks_with_multiple_errors, 1)

    def test_both_text_codecs_preserve_unicode_through_all_paths(self):
        text = "  Arabic \u0645\u0631\u062d\u0628\u0627\r\n e\u0301\U0001f642 "
        for algorithm, codec in (("shannon-fano", CodecID.SHANNON_FANO), ("huffman", CodecID.HUFFMAN)):
            with self.subTest(algorithm=algorithm):
                result = pipeline.transmit_text(text, algorithm, zero_noise=True)
                for reception in (result.clean, result.direct.reception, result.coded.reception):
                    self.assertEqual(reception.codec_id, codec)
                    self.assertEqual(reception.output, text)
                    self.assertEqual(reception.framing_status, "passed")
                    self.assertEqual(reception.crc_status, "passed")
                    self.assertEqual(reception.source_status, "decoded")
                self.assertEqual(result.utf8_byte_count, len(text.encode("utf-8")))
                self.assertEqual(result.correction.status, "no channel errors")
                self.assertEqual(result.direct.frame_ber, 0)
                self.assertEqual(result.coded.frame_ber, 0)
                self.assertIsNone(result.image_quality)

    def test_empty_text_has_frame_and_zero_error_rates(self):
        for algorithm in ("shannon-fano", "huffman"):
            with self.subTest(algorithm=algorithm):
                result = pipeline.transmit_text("", algorithm, zero_noise=True)
                self.assertEqual(result.source.encoded_bits, "")
                self.assertEqual(result.clean.output, "")
                self.assertEqual(result.direct.reception.output, "")
                self.assertEqual(result.coded.reception.output, "")
                self.assertGreater(result.frame_bit_count, 0)
                self.assertEqual(result.direct.channel.ber, 0)
                self.assertEqual(result.coded.channel.ber, 0)

    def test_odd_image_dimensions_and_quality_without_noise(self):
        rgb = np.full((9, 17, 3), 125, np.uint8)
        result = pipeline.transmit_image(rgb, zero_noise=True)
        self.assertEqual(result.clean.output.shape, rgb.shape)
        np.testing.assert_array_equal(result.clean.output, result.direct.reception.output)
        np.testing.assert_array_equal(result.clean.output, result.coded.reception.output)
        quality = result.image_quality
        self.assertGreater(quality.original_vs_clean[0], 0)
        self.assertEqual(quality.clean_vs_direct, (0, float("inf")))
        self.assertEqual(quality.clean_vs_corrected, (0, float("inf")))
        self.assertEqual(quality.original_vs_direct, quality.original_vs_clean)
        self.assertEqual(quality.original_vs_corrected, quality.original_vs_clean)

    def test_each_image_reception_verifies_crc_once(self):
        rgb = np.full((9, 17, 3), 125, np.uint8)
        decode_frame = pipeline._decode_frame
        checks_per_reception = []
        with patch.object(frame, "crc32", wraps=crc32) as checksum:
            def receive(*args, **kwargs):
                before = checksum.call_count
                result = decode_frame(*args, **kwargs)
                checks_per_reception.append(checksum.call_count - before)
                return result

            with patch.object(pipeline, "_decode_frame", side_effect=receive):
                result = pipeline.transmit_image(rgb, zero_noise=True)

        self.assertEqual(checks_per_reception, [1, 1, 1])
        # One write, one sender-layout reference for the damage preview, and
        # three verifications.
        self.assertEqual(checksum.call_count, 5)
        for reception in (result.clean, result.direct.reception, result.coded.reception):
            self.assertEqual(reception.crc_status, "passed")
            self.assertEqual(reception.source_status, "decoded")

    def test_seeded_gaussian_runs_replay_for_text_and_image(self):
        cases = (
            (pipeline.transmit_text, ("Communication", "huffman")),
            (pipeline.transmit_image, (np.full((9, 17, 3), 125, np.uint8),)),
        )
        for transmit, arguments in cases:
            with self.subTest(transmit=transmit.__name__):
                first = transmit(*arguments, seed=317, eb_n0_db=-4, diagnostic_limit=6)
                again = transmit(*arguments, seed=317, eb_n0_db=-4, diagnostic_limit=6)
                self.assertEqual(first.seed, 317)
                frame_bits = first.frame_bit_count
                sent = 7 * ((frame_bits + 3) // 4)
                # One transmission, so both receivers report the same channel result.
                self.assertIs(first.direct.channel, first.coded.channel)
                for actual, replay in ((first.direct, again.direct), (first.coded, again.coded)):
                    self.assertEqual(actual.channel, replay.channel)
                    self.assertEqual(actual.channel.seed, 317)
                    self.assertEqual(actual.channel.branch_id, 0)
                    self.assertEqual(actual.channel.noise_mode, "gaussian")
                    self.assertGreater(actual.channel.error_count, 0)
                    self.assertEqual(actual.channel.transmitted_bit_count, sent)
                    self.assertEqual(actual.channel.rate, frame_bits / sent)
                    self.assertEqual(actual.channel.ber, actual.channel.error_count / sent)
                    self.assertEqual(actual.frame_ber, actual.frame_bit_errors / frame_bits)

    def test_generated_seed_is_shared_and_can_replay_the_single_transmission(self):
        first = pipeline.transmit_text("run seed", "huffman", diagnostic_limit=4)
        self.assertIsInstance(first.seed, int)
        self.assertIs(first.direct.channel, first.coded.channel)
        self.assertEqual(first.coded.channel.seed, first.seed)
        again = pipeline.transmit_text("run seed", "huffman", seed=first.seed, diagnostic_limit=4)
        self.assertEqual(first.coded.channel, again.coded.channel)
        self.assertEqual(first.direct.channel, again.direct.channel)

    def test_one_flip_in_the_magic_is_corrected_and_only_previewed_by_the_direct_path(self):
        with _inject_flips(2):
            result = pipeline.transmit_text("correction", "huffman", diagnostic_limit=4,
                                            hamming_diagnostic_limit=0)
        self.assertEqual(result.clean.output, "correction")
        self.assertIs(result.direct.channel, result.coded.channel)
        self.assertEqual(result.coded.reception.output, "correction")
        self.assertEqual(result.coded.reception.crc_status, "passed")
        self.assertEqual(result.coded.reception.hamming.indicated_block_count, 1)
        self.assertEqual(result.correction.status, "succeeded")
        self.assertEqual(result.correction.data_errors_before, 1)
        self.assertEqual(result.correction.corrected_data_bits, 1)
        self.assertEqual(result.correction.remaining_data_errors, 0)
        self.assertEqual(result.correction.newly_introduced_data_errors, 0)
        self.assertEqual(result.correction.parity_bit_errors, 0)
        self.assertEqual(result.coded.frame_ber, 0)
        direct = result.direct.reception
        self.assertEqual(result.direct.frame_bit_errors, 1)
        self.assertEqual(result.direct.frame_ber, 1 / result.frame_bit_count)
        self.assertEqual(direct.framing_status, "failed")
        self.assertEqual(direct.source_status, "unverified")
        self.assertIn("magic", direct.error)
        self.assertIsNotNone(direct.warning)
        # The damage is still visible: the preview shows the text that arrived.
        self.assertEqual(direct.output, "correction")

    def test_two_parity_errors_miscorrect_one_data_bit_and_the_direct_path_stays_clean(self):
        with _inject_flips(coded=(-7, -6)):
            result = pipeline.transmit_text("CRC", "shannon-fano")
        # Parity positions carry no data, so the direct path never sees them.
        self.assertEqual(result.direct.reception.output, "CRC")
        self.assertEqual(result.direct.reception.crc_status, "passed")
        self.assertEqual(result.direct.frame_bit_errors, 0)
        coded = result.coded.reception
        self.assertEqual(coded.crc_status, "failed")
        self.assertEqual(coded.source_status, "unverified")
        self.assertIsNotNone(coded.output)
        self.assertIn("CRC", coded.error)
        self.assertEqual(result.coded.channel.error_count, 2)
        self.assertEqual(result.correction.status, "failed")
        self.assertEqual(result.correction.corrected_data_bits, 0)
        self.assertEqual(result.correction.remaining_data_errors, 1)
        self.assertEqual(result.correction.newly_introduced_data_errors, 1)
        self.assertEqual(result.correction.parity_bit_errors, 2)
        self.assertEqual(result.correction.frame_ber_before, 0)
        self.assertEqual(result.coded.frame_ber, 1 / result.frame_bit_count)

    def test_partial_correction_across_multiple_blocks_for_image(self):
        rgb = np.full((9, 17, 3), 125, np.uint8)
        with _inject_flips(coded=(-12, -7, -6)):
            result = pipeline.transmit_image(rgb, diagnostic_limit=1, hamming_diagnostic_limit=1)
        self.assertEqual(result.correction.status, "partially succeeded")
        self.assertEqual(result.correction.data_errors_before, 1)
        self.assertEqual(result.correction.corrected_data_bits, 1)
        self.assertEqual(result.correction.remaining_data_errors, 1)
        self.assertEqual(result.correction.newly_introduced_data_errors, 1)
        self.assertEqual(result.correction.parity_bit_errors, 2)
        self.assertEqual(result.coded.channel.error_count, 3)
        self.assertEqual(result.coded.reception.hamming.indicated_block_count, 2)
        self.assertEqual(len(result.coded.reception.hamming.blocks), 1)
        self.assertEqual(result.coded.reception.crc_status, "failed")
        self.assertEqual(result.coded.reception.source_status, "unverified")
        self.assertEqual(result.coded.reception.output.shape, rgb.shape)
        self.assertEqual(result.image_quality.clean_vs_direct, (0, float("inf")))
        self.assertIsNotNone(result.image_quality.clean_vs_corrected)
        self.assertIsNotNone(result.image_quality.original_vs_corrected)

    def test_parity_only_correction_has_no_data_errors(self):
        with _inject_flips(coded=(-7,)):
            result = pipeline.transmit_text("parity", "huffman")
        self.assertEqual(result.coded.reception.output, "parity")
        self.assertEqual(result.direct.reception.output, "parity")
        self.assertEqual(result.correction.status, "succeeded")
        self.assertEqual(result.correction.corrected_data_bits, 0)
        self.assertEqual(result.correction.parity_bit_errors, 1)
        self.assertEqual(result.coded.frame_ber, 0)
        self.assertEqual(result.direct.frame_bit_errors, 0)

    def test_unreadable_metadata_reports_the_error_without_inventing_output(self):
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        valid = serialize_frame(CodecID.HUFFMAN, metadata, "0")
        # Overwrite the metadata JSON with bytes that cannot be read at all.
        payload_start = len(valid) - 5
        body = valid[:16] + b"\xff" * (payload_start - 16) + valid[payload_start:-4]
        received = pipeline.receive_bits(frame_bytes_to_bits(body + pack(">I", crc32(body))))
        self.assertEqual(received.framing_status, "failed")
        self.assertIsNone(received.output)
        self.assertIsNotNone(received.error)
        self.assertEqual(received.source_status, "not_attempted")

    def test_receiver_rejects_invalid_metadata(self):
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        wire = serialize_frame(CodecID.HUFFMAN, metadata, "0", include_crc=False)
        malformed = wire.replace(b'"symbol_count":1', b'"symbol_count":2')
        received = pipeline.receive_bits(frame_bytes_to_bits(malformed))
        self.assertEqual(received.framing_status, "failed")
        self.assertEqual(received.crc_status, "absent")
        self.assertEqual(received.source_status, "not_attempted")
        self.assertIn("symbol count", received.error)

    def test_valid_crc_is_reported_when_metadata_is_invalid(self):
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        valid = serialize_frame(CodecID.HUFFMAN, metadata, "0")
        body = valid[:-4].replace(b'"symbol_count":1', b'"symbol_count":2')
        wire = body + pack(">I", crc32(body))
        with patch.object(pipeline, "decode_text") as decode:
            received = pipeline.receive_bits(frame_bytes_to_bits(wire))
        decode.assert_not_called()
        self.assertEqual(received.framing_status, "failed")
        self.assertEqual(received.crc_status, "passed")
        self.assertEqual(received.source_status, "unverified")
        self.assertIn("symbol count", received.error)
        # The preview decodes what the damaged metadata claims: two symbols.
        self.assertEqual(received.output, "aa")
        self.assertIn("Unverified", received.warning)

    def test_failed_crc_previews_the_damaged_payload_without_trusting_it(self):
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        valid = serialize_frame(CodecID.HUFFMAN, metadata, "0")
        wire = valid[:-1] + bytes([valid[-1] ^ 1])
        with patch.object(pipeline, "decode_text") as decode:
            received = pipeline.receive_bits(frame_bytes_to_bits(wire))
        # The authoritative decoder is never run on bytes that failed their checks.
        decode.assert_not_called()
        self.assertEqual(received.framing_status, "failed")
        self.assertEqual(received.crc_status, "failed")
        self.assertEqual(received.source_status, "unverified")
        self.assertEqual(received.output, "a")
        self.assertIsNotNone(received.warning)

    def test_nonzero_payload_padding_is_previewed_but_still_rejected(self):
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        valid = serialize_frame(CodecID.HUFFMAN, metadata, "0")
        body = valid[:-5] + bytes([valid[-5] | 1])
        wire = body + pack(">I", crc32(body))
        with patch.object(pipeline, "decode_text") as decode:
            received = pipeline.receive_bits(frame_bytes_to_bits(wire))
        decode.assert_not_called()
        self.assertEqual(received.framing_status, "failed")
        self.assertEqual(received.crc_status, "passed")
        self.assertEqual(received.source_status, "unverified")
        self.assertIn("padding", received.error)
        self.assertEqual(received.output, "a")

    def test_invalid_json_metadata_still_raises_frame_error(self):
        valid = serialize_frame(CodecID.HUFFMAN, {"symbol_count": 1, "codebook": [["a", "0"]]}, "0")
        cases = (
            (b'{"symbol_count":', "valid UTF-8 JSON"),
            (b'{"symbol_count":1,"symbol_count":2}', "Duplicate key"),
            (b'{"symbol_count":1,"codebook":"\xff"}', "valid UTF-8 JSON"),
        )
        for metadata, message in cases:
            with self.subTest(metadata=metadata):
                header = valid[:8] + pack(">I", len(metadata)) + valid[12:16]
                body = header + metadata + valid[-5:-4]
                with self.assertRaisesRegex(frame.FrameError, message) as error:
                    frame.parse_frame(body + pack(">I", crc32(body)))
                self.assertEqual(error.exception.crc_status, "passed")

    def test_unexpected_metadata_object_hook_errors_propagate_through_receiver(self):
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        bits = frame_bytes_to_bits(serialize_frame(CodecID.HUFFMAN, metadata, "0"))
        for error_type in (ValueError, TypeError, RuntimeError):
            with self.subTest(error_type=error_type), patch.object(
                frame, "_unique_object", side_effect=error_type("unexpected metadata hook failure")
            ):
                with self.assertRaisesRegex(error_type, "unexpected metadata hook failure"):
                    pipeline.receive_bits(bits)

    def test_bounded_error_positions_preserve_full_counts_and_order(self):
        baseline = pipeline.transmit_text("positions", "huffman", zero_noise=True)
        frame_length = baseline.frame_bit_count
        coded_length = baseline.coded.channel.transmitted_bit_count
        self.assertEqual(coded_length, baseline.direct.channel.transmitted_bit_count)
        # One data bit and one parity bit in each of the last two codewords.
        flips = (coded_length - 12, coded_length - 14, coded_length - 5, coded_length - 7)
        for limit in (0, 1, 8):
            with self.subTest(limit=limit), _inject_flips(*flips):
                result = pipeline.transmit_text("positions", "huffman", diagnostic_limit=limit)
                self.assertIs(result.direct.channel, result.coded.channel)
                self.assertEqual(result.direct.channel.error_count, 4)
                self.assertEqual(result.direct.frame_bit_errors, 2)
                self.assertEqual(result.correction.data_errors_before, 2)
                self.assertEqual(result.correction.parity_bit_errors, 2)
                self.assertEqual(len(result.direct.channel.error_positions), min(limit, 4))
                self.assertEqual(len(result.direct.frame_error_positions), min(limit, 2))
                self.assertEqual(len(result.correction.parity_error_positions), min(limit, 2))
                self.assertEqual(result.correction.parity_error_positions,
                                 tuple(sorted(p for p in flips if (coded_length - p) in (14, 7)))[:limit])
                for branch in (result.direct, result.coded):
                    self.assertEqual(branch.raw_error_positions_truncated, limit < branch.channel.error_count)
                    self.assertEqual(branch.frame_error_positions_truncated,
                                     limit < branch.frame_bit_errors)
                self.assertEqual(result.correction.parity_positions_truncated, limit < 2)

    def test_quality_comparison_requires_matching_shapes(self):
        reference = np.zeros((9, 17, 3), np.uint8)
        self.assertIsNone(pipeline._quality(reference, np.zeros((17, 9, 3), np.uint8)))
        self.assertIsNone(pipeline._quality("text", reference))
        self.assertEqual(pipeline._quality(reference, reference), (0, float("inf")))

    def test_receiver_uses_received_frame_and_derives_coded_length(self):
        metadata = {"symbol_count": 2, "codebook": [["b", "0"]]}
        bits = frame_bytes_to_bits(serialize_frame(CodecID.HUFFMAN, metadata, "00", include_crc=False))
        coded = encode_bits(bits).encoded_bits
        self.assertEqual(pipeline.receive_bits(bits).output, "bb")
        received = pipeline.receive_bits(coded, coded=True)
        self.assertEqual(received.output, "bb")
        self.assertEqual(received.crc_status, "absent")
        self.assertEqual(received.hamming.data_bits, bits)
        malformed = pipeline.receive_bits(coded[:-7], coded=True)
        self.assertIn("14 bits", malformed.error)
        self.assertIsNone(malformed.hamming)

    def test_source_failure_keeps_passing_crc_and_unexpected_error_propagates(self):
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        bad = serialize_frame(CodecID.HUFFMAN, metadata, "1")
        result = pipeline.receive_bits(frame_bytes_to_bits(bad))
        self.assertEqual(result.framing_status, "passed")
        self.assertEqual(result.crc_status, "passed")
        self.assertEqual(result.source_status, "failed")
        self.assertIsNone(result.output)

        valid = serialize_frame(CodecID.HUFFMAN, metadata, "0")
        for error_type in (ValueError, TypeError, RuntimeError):
            with self.subTest(error_type=error_type), patch.object(
                pipeline, "decode_text", side_effect=error_type("unexpected")
            ):
                with self.assertRaisesRegex(error_type, "unexpected"):
                    pipeline.receive_bits(frame_bytes_to_bits(valid))

    def test_incomplete_source_codeword_preserves_crc(self):
        metadata = {"symbol_count": 2, "codebook": [["a", "0"], ["b", "10"]]}
        wire = serialize_frame(CodecID.HUFFMAN, metadata, "01")
        result = pipeline.receive_bits(frame_bytes_to_bits(wire))
        self.assertEqual(result.framing_status, "passed")
        self.assertEqual(result.crc_status, "passed")
        self.assertEqual(result.source_status, "failed")
        self.assertIn("incomplete codeword", result.error)

    def test_incomplete_image_payload_is_a_source_failure(self):
        encoded = encode_image(np.full((8, 8, 3), 128, np.uint8))
        wire = serialize_frame(CodecID.IMAGE, encoded.metadata, encoded.payload_bits[:-1])
        result = pipeline.receive_bits(frame_bytes_to_bits(wire))
        self.assertEqual(result.framing_status, "passed")
        self.assertEqual(result.crc_status, "passed")
        self.assertEqual(result.source_status, "failed")
        self.assertIn("Truncated image block", result.error)

    def test_hamming_reports_bad_input_but_propagates_unexpected_value_error(self):
        malformed = pipeline.receive_bits("x" + "0" * 13, coded=True)
        self.assertIn("only 0 and 1", malformed.error)
        self.assertIsNone(malformed.hamming)
        metadata = {"symbol_count": 1, "codebook": [["a", "0"]]}
        wire = serialize_frame(CodecID.HUFFMAN, metadata, "0")
        coded = encode_bits(frame_bytes_to_bits(wire)).encoded_bits
        with patch.object(pipeline, "decode_bits", side_effect=ValueError("unexpected Hamming failure")):
            with self.assertRaisesRegex(ValueError, "unexpected Hamming failure"):
                pipeline.receive_bits(coded, coded=True)


class HammingModeTests(unittest.TestCase):
    """The coding scheme is a real choice: it changes the bits on the channel."""

    TEXT = "information theory shows how a message survives a noisy channel"

    def test_eight_four_sends_two_bits_per_frame_bit_and_decodes_cleanly(self):
        result = pipeline.transmit_text(self.TEXT, "shannon-fano", zero_noise=True,
                                        hamming_mode="8,4")
        self.assertEqual(result.hamming_mode, "8,4")
        self.assertEqual(result.hamming_rate, "1/2")
        blocks = -(-result.frame_bit_count // 4)     # four data bits per block, padded
        self.assertEqual(result.coded.channel.transmitted_bit_count, 8 * blocks)
        self.assertEqual(result.coded.reception.output, self.TEXT)
        self.assertEqual(result.correction.status, "no channel errors")

    def test_seven_four_keeps_its_rate(self):
        result = pipeline.transmit_text(self.TEXT, "shannon-fano", zero_noise=True)
        self.assertEqual(result.hamming_mode, "7,4")
        self.assertEqual(result.hamming_rate, "4/7")
        self.assertGreater(result.coded.channel.transmitted_bit_count, result.frame_bit_count)

    def test_the_two_modes_transmit_different_streams_and_report_different_numbers(self):
        common = dict(eb_n0_db=4.0, seed=11)
        seven = pipeline.transmit_text(self.TEXT, "shannon-fano", **common)
        eight = pipeline.transmit_text(self.TEXT, "shannon-fano", hamming_mode="8,4", **common)
        self.assertNotEqual(seven.coded.channel.transmitted_bit_count,
                            eight.coded.channel.transmitted_bit_count)
        self.assertNotEqual(seven.coded.channel.error_count, eight.coded.channel.error_count)
        self.assertNotEqual(seven.coded.channel.ber, eight.coded.channel.ber)

    def test_only_the_extended_code_reports_blocks_it_refuses_to_correct(self):
        found = 0
        for seed in range(40):
            eight = pipeline.transmit_text(self.TEXT, "shannon-fano", eb_n0_db=3.0, seed=seed,
                                           hamming_mode="8,4")
            seven = pipeline.transmit_text(self.TEXT, "shannon-fano", eb_n0_db=3.0, seed=seed)
            self.assertEqual(seven.correction.detected_uncorrectable_blocks, 0)
            found += eight.correction.detected_uncorrectable_blocks
        self.assertGreater(found, 0)

    def test_images_follow_the_selected_scheme(self):
        rgb = np.full((16, 16, 3), 90, np.uint8)
        result = pipeline.transmit_image(rgb, 80, zero_noise=True, hamming_mode="8,4")
        self.assertEqual(result.hamming_mode, "8,4")
        blocks = -(-result.frame_bit_count // 4)
        self.assertEqual(result.coded.channel.transmitted_bit_count, 8 * blocks)
        np.testing.assert_array_equal(result.coded.reception.output, rgb)

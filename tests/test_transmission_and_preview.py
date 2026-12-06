"""Tests for the two assignment-mandated behaviours.

1. One transmission: the frame is Hamming-encoded once, it crosses the AWGN
   channel once, and the same received bits feed the correcting receiver and
   the direct receiver.
2. A frame that fails its magic, format or CRC checks is still decoded as far
   as possible, and that output is always marked unverified.
"""

import unittest
from unittest.mock import patch
from zlib import crc32

import numpy as np

from infotheory import frame, pipeline
from infotheory.awgn import simulate_awgn
from infotheory.frame import CodecID, frame_bytes_to_bits, parse_frame, serialize_frame
from infotheory.hamming import (
    HammingInputError, decode_bits_without_correction, encode_bits,
)
from infotheory.image_codec import encode_image


def _counted_flips(positions=()):
    """Patch the channel, count calls, and flip the requested positions."""
    calls = []
    flips = set(positions)

    def transmit(bits, eb_n0_db, **options):
        calls.append({"bit_count": len(bits), "options": options})
        samples = ((-2 if bit == "0" else 2) if index in flips else 0
                   for index, bit in enumerate(bits))
        return simulate_awgn(bits, eb_n0_db, noise_samples=samples, **options)

    return calls, patch.object(pipeline, "simulate_awgn", side_effect=transmit)


class HammingDirectPathTests(unittest.TestCase):
    def test_direct_path_takes_data_positions_without_correcting(self):
        data = "1011001110001111"
        coded = encode_bits(data).encoded_bits
        self.assertEqual(decode_bits_without_correction(coded, len(data)), data)

    def test_direct_path_keeps_data_errors_and_drops_parity_errors(self):
        data = "1011001110001111"
        coded = encode_bits(data).encoded_bits
        # Flip one parity bit of the first codeword and one data bit of the second.
        damaged = ("1" if coded[0] == "0" else "0") + coded[1:9] + \
                  ("1" if coded[9] == "0" else "0") + coded[10:]
        # Index 0 is a parity position, index 9 is the first data bit of block 1.
        expected = data[:4] + ("1" if data[4] == "0" else "0") + data[5:]
        self.assertEqual(decode_bits_without_correction(damaged, len(data)), expected)

    def test_direct_path_trims_padding_bits(self):
        data = "101"  # three bits pad to one full block
        coded = encode_bits(data).encoded_bits
        self.assertEqual(decode_bits_without_correction(coded, len(data)), data)

    def test_direct_path_rejects_wrong_block_counts(self):
        with self.assertRaises(HammingInputError):
            decode_bits_without_correction("0" * 13, 8)
        with self.assertRaises(HammingInputError):
            decode_bits_without_correction("0" * 14, -1)
        with self.assertRaises(HammingInputError):
            decode_bits_without_correction("2" * 14, 8)


class SingleTransmissionTests(unittest.TestCase):
    def test_text_transmission_uses_one_channel_pass(self):
        calls, patched = _counted_flips()
        with patched:
            result = pipeline.transmit_text("one channel", "huffman")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["bit_count"], result.coded.channel.transmitted_bit_count)
        self.assertEqual(calls[0]["options"]["branch_id"], 0)

    def test_image_transmission_uses_one_channel_pass(self):
        calls, patched = _counted_flips()
        with patched:
            pipeline.transmit_image(np.full((9, 17, 3), 120, np.uint8))
        self.assertEqual(len(calls), 1)

    def test_both_receivers_read_the_same_received_bits(self):
        result = pipeline.transmit_text("shared reception", "shannon-fano", seed=11, eb_n0_db=1)
        self.assertIs(result.direct.channel, result.coded.channel)
        received = result.coded.channel.received_bits
        # The direct receiver reads the data positions of those same bits.
        direct_bits = decode_bits_without_correction(received, result.frame_bit_count)
        reference = parse_frame(result.frame_bytes)
        self.assertEqual(pipeline.receive_bits(direct_bits, reference=reference).output,
                         result.direct.reception.output)
        # The correcting receiver decodes the same bits after syndrome correction.
        self.assertEqual(pipeline.receive_bits(received, coded=True, reference=reference).output,
                         result.coded.reception.output)

    def test_direct_errors_equal_errors_before_correction(self):
        for snr in (0.0, 2.0, 4.0):
            with self.subTest(eb_n0_db=snr):
                result = pipeline.transmit_text("count the errors", "huffman", seed=5, eb_n0_db=snr)
                sent = frame_bytes_to_bits(result.frame_bytes)
                got = decode_bits_without_correction(result.coded.channel.received_bits,
                                                     result.frame_bit_count)
                self.assertEqual(result.direct.frame_bit_errors,
                                 sum(1 for a, b in zip(sent, got) if a != b))
                self.assertEqual(result.direct.frame_bit_errors,
                                 result.correction.data_errors_before)

    def test_clean_run_needs_no_preview(self):
        result = pipeline.transmit_text("shared reception", "shannon-fano", zero_noise=True)
        self.assertIs(result.direct.channel, result.coded.channel)
        for reception in (result.direct.reception, result.coded.reception):
            self.assertEqual(reception.source_status, "decoded")
            self.assertFalse(reception.assisted)
            self.assertEqual(reception.output, "shared reception")

    def test_parity_error_is_invisible_to_the_direct_receiver(self):
        coded_length = pipeline.transmit_text("parity path", "huffman", zero_noise=True) \
            .coded.channel.transmitted_bit_count
        _calls, patched = _counted_flips((coded_length - 7,))
        with patched:
            result = pipeline.transmit_text("parity path", "huffman")
        self.assertEqual(result.direct.frame_bit_errors, 0)
        self.assertEqual(result.direct.reception.crc_status, "passed")
        self.assertEqual(result.direct.reception.output, "parity path")


class DamagedFramePreviewTests(unittest.TestCase):
    def _wire(self, payload="a", crc=True):
        metadata = {"symbol_count": len(payload), "codebook": [["a", "0"]]}
        return serialize_frame(CodecID.HUFFMAN, metadata, "0" * len(payload), include_crc=crc)

    def test_crc_failure_previews_output_and_says_unverified(self):
        wire = bytearray(self._wire())
        wire[-1] ^= 1
        received = pipeline.receive_bits(frame_bytes_to_bits(bytes(wire)))
        self.assertEqual(received.framing_status, "failed")
        self.assertEqual(received.crc_status, "failed")
        self.assertEqual(received.source_status, "unverified")
        self.assertEqual(received.output, "a")
        self.assertIn("Unverified", received.warning)
        self.assertIsNotNone(received.error)

    def test_preview_is_never_reported_as_decoded(self):
        wire = bytearray(self._wire())
        wire[-1] ^= 1
        received = pipeline.receive_bits(frame_bytes_to_bits(bytes(wire)))
        self.assertNotEqual(received.source_status, "decoded")
        self.assertEqual(received.framing_status, "failed")

    def test_damaged_magic_still_yields_a_preview(self):
        wire = bytearray(self._wire())
        wire[0] ^= 0x01  # damage the first magic byte only
        received = pipeline.receive_bits(frame_bytes_to_bits(bytes(wire)))
        self.assertEqual(received.framing_status, "failed")
        self.assertIn("magic", received.error)
        self.assertEqual(received.source_status, "unverified")
        self.assertEqual(received.output, "a")

    def test_damaged_lengths_are_recovered_by_scanning(self):
        wire = bytearray(self._wire())
        wire[12] ^= 0x01  # the payload-length field is wrong
        received = pipeline.receive_bits(frame_bytes_to_bits(bytes(wire)))
        self.assertEqual(received.source_status, "unverified")
        self.assertEqual(received.output, "a")
        self.assertIn("scanning", received.warning)

    def test_image_crc_failure_previews_an_image_of_the_same_size(self):
        rgb = np.full((9, 17, 3), 120, np.uint8)
        encoded = encode_image(rgb)
        wire = bytearray(encoded.frame_bytes)
        wire[-1] ^= 1
        received = pipeline.receive_bits(frame_bytes_to_bits(bytes(wire)))
        self.assertEqual(received.source_status, "unverified")
        self.assertIsInstance(received.output, np.ndarray)
        self.assertEqual(received.output.shape, rgb.shape)

    def test_unreadable_bytes_report_an_error_instead_of_output(self):
        received = pipeline.receive_bits(frame_bytes_to_bits(b"not a frame at all"))
        self.assertEqual(received.framing_status, "failed")
        self.assertIsNone(received.output)
        self.assertIsNotNone(received.error)

    def test_lenient_parse_rejects_truncated_input(self):
        with self.assertRaises(frame.FrameError):
            frame.parse_frame_lenient(b"ITF1")
        with self.assertRaises(frame.FrameError):
            frame.parse_frame_lenient(b"ITF1" + b"\x00" * 12)

    def test_authoritative_decoder_is_not_used_on_damaged_bytes(self):
        wire = bytearray(self._wire())
        wire[-1] ^= 1
        with patch.object(pipeline, "decode_text") as decode:
            pipeline.receive_bits(frame_bytes_to_bits(bytes(wire)))
        decode.assert_not_called()

    def test_valid_frame_still_decodes_normally(self):
        received = pipeline.receive_bits(frame_bytes_to_bits(self._wire()))
        self.assertEqual(received.source_status, "decoded")
        self.assertIsNone(received.warning)
        self.assertEqual(received.output, "a")


if __name__ == "__main__":
    unittest.main()


class DiagramFlowTests(unittest.TestCase):
    """The dashboard path: source coding, channel, decoding, no frame around it."""

    TEXT = "هندسة الاتصالات Information Theory 2026 - Hamming (7,4) demo"

    def test_payload_is_exactly_the_source_bitstream(self):
        from infotheory.text_codec import encode_text
        source = encode_text(self.TEXT, "shannon-fano")
        result = pipeline.transmit_text(self.TEXT, "shannon-fano", seed=1, use_frame=False)
        self.assertEqual(result.frame_bit_count, len(source.encoded_bits))
        self.assertEqual(result.coded.channel.transmitted_bit_count,
                         7 * ((len(source.encoded_bits) + 3) // 4))

    def test_one_channel_pass_and_shared_bits(self):
        result = pipeline.transmit_text(self.TEXT, "shannon-fano", seed=1, eb_n0_db=6, use_frame=False)
        self.assertIs(result.direct.channel, result.coded.channel)

    def test_corrected_path_recovers_and_direct_path_shows_damage(self):
        result = pipeline.transmit_text(self.TEXT, "shannon-fano", seed=7, eb_n0_db=6, use_frame=False)
        self.assertEqual(result.coded.reception.output, self.TEXT)
        self.assertNotEqual(result.direct.reception.output, self.TEXT)
        self.assertEqual(result.correction.status, "succeeded")
        self.assertEqual(result.direct.frame_bit_errors, result.correction.data_errors_before)

    def test_clean_decode_matches_the_source(self):
        result = pipeline.transmit_text(self.TEXT, "huffman", zero_noise=True, use_frame=False)
        self.assertEqual(result.clean.output, self.TEXT)
        self.assertEqual(result.direct.reception.output, self.TEXT)
        self.assertEqual(result.coded.reception.output, self.TEXT)

    def test_hamming_diagnostics_are_still_reported(self):
        result = pipeline.transmit_text(self.TEXT, "huffman", seed=7, eb_n0_db=6, use_frame=False)
        hamming = result.coded.reception.hamming
        self.assertIsNotNone(hamming)
        self.assertGreater(hamming.indicated_block_count, 0)
        self.assertEqual(result.correction.remaining_data_errors, 0)

    def test_images_work_without_a_frame(self):
        rgb = np.full((9, 17, 3), 120, np.uint8)
        result = pipeline.transmit_image(rgb, quality=50, seed=3, zero_noise=True, use_frame=False)
        np.testing.assert_array_equal(result.coded.reception.output, rgb)
        self.assertEqual(result.coded.reception.source_status, "decoded")
        noisy = pipeline.transmit_image(rgb, quality=50, seed=3, eb_n0_db=4, use_frame=False)
        self.assertIsNotNone(noisy.direct.reception.output)
        self.assertIsNotNone(noisy.coded.reception.output)

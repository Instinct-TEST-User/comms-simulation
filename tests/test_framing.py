"""Wire-format and receiver tests for source frames."""

import json
from struct import pack, unpack_from
import unittest
from zlib import crc32

from infotheory.frame import (
    CRCError,
    CodecID,
    DEFAULT_MAX_FRAME_BYTES,
    FrameError,
    frame_bits_to_bytes,
    frame_bytes_to_bits,
    pack_payload_bits,
    parse_frame,
    serialize_frame,
    unpack_payload_bits,
)
from infotheory.prefix import PrefixLimits
from infotheory.text_codec import decode_text, encode_text


def _text_metadata(bits):
    return {
        "symbol_count": len(bits),
        "codebook": [[symbol, bit] for symbol, bit in zip("AB", "01") if bit in bits],
    }


def _wire_frame(metadata, payload=b"\x00", bit_length=1, codec=2):
    """Build a frame independently to send metadata the serializer would reject."""
    return pack(">4sBBBBII", b"ITF1", 1, codec, 0, 0, len(metadata), bit_length) + metadata + payload


def _image_metadata():
    return {
        "width": 9,
        "height": 8,
        "quantization_tables": [[[value] * 8 for _ in range(8)] for value in (16, 17)],
        "codebook": [[[63, 0], "0"], [[1, -17], "1"]],
    }


class BitPackingTests(unittest.TestCase):
    def test_direct_frame_converters_reject_oversized_inputs_by_default(self):
        size = DEFAULT_MAX_FRAME_BYTES + 1
        with self.assertRaisesRegex(FrameError, "configured limit"):
            frame_bytes_to_bits(bytes(size))
        with self.assertRaisesRegex(FrameError, "configured limit"):
            frame_bits_to_bytes("0" * (8 * size))

    def test_direct_frame_converters_respect_the_configured_limit(self):
        data = b"\xa0\x01"
        bits = "1010000000000001"
        self.assertEqual(frame_bytes_to_bits(data, max_frame_bytes=2), bits)
        self.assertEqual(frame_bits_to_bytes(bits, max_frame_bytes=2), data)
        with self.assertRaisesRegex(FrameError, "configured limit of 1 bytes"):
            frame_bytes_to_bits(data, max_frame_bytes=1)
        with self.assertRaisesRegex(FrameError, "configured limit of 1 bytes"):
            frame_bits_to_bytes(bits, max_frame_bytes=1)

    def test_packs_msb_first_with_zero_low_padding(self):
        cases = (("", b""), ("1", b"\x80"), ("10100001101", b"\xa1\xa0"))
        for bits, expected in cases:
            with self.subTest(bits=bits):
                self.assertEqual(pack_payload_bits(bits), expected)
                self.assertEqual(unpack_payload_bits(expected, len(bits)), bits)

    def test_rejects_wrong_byte_length_and_nonzero_padding(self):
        for data, length in ((b"", 1), (b"\x00", 0), (b"\x81", 1), (b"\x00", -1)):
            with self.subTest(data=data, length=length), self.assertRaises(FrameError):
                unpack_payload_bits(data, length)

    def test_converts_all_byte_values_to_canonical_frame_bits(self):
        self.assertEqual(frame_bytes_to_bits(b"\x00\x01\xa0"), "000000000000000110100000")
        all_bytes = bytes(range(256))
        self.assertEqual(frame_bits_to_bytes(frame_bytes_to_bits(all_bytes)), all_bytes)

    def test_rejects_invalid_bit_strings(self):
        for bits in ("10x", "10\n", "1\u0660", b"10"):
            with self.subTest(bits=bits), self.assertRaisesRegex(FrameError, "Bits must"):
                pack_payload_bits(bits)
        for bits in ("10", "0000000x"):
            with self.subTest(bits=bits), self.assertRaises(FrameError):
                frame_bits_to_bytes(bits)
        with self.assertRaisesRegex(FrameError, "only 0 and 1"):
            serialize_frame(CodecID.HUFFMAN, _text_metadata("0"), "x")


class FrameTests(unittest.TestCase):
    def test_round_trips_every_padding_count_and_both_crc_modes(self):
        for length in range(34):
            bits = ("00110101" * 5)[:length]
            metadata = _text_metadata(bits)
            for include_crc in (False, True):
                with self.subTest(length=length, include_crc=include_crc):
                    wire = serialize_frame(CodecID.HUFFMAN, metadata, bits, include_crc=include_crc)
                    metadata_size, payload_length = unpack_from(">II", wire, 8)
                    self.assertEqual(payload_length, length)
                    self.assertEqual(len(wire), 16 + metadata_size + (length + 7) // 8 + 4 * include_crc)
                    decoded = parse_frame(frame_bits_to_bytes(frame_bytes_to_bits(wire)))
                    self.assertEqual(decoded.codec_id, CodecID.HUFFMAN)
                    self.assertEqual(decoded.payload_bits, bits)
                    self.assertEqual(decoded.metadata, metadata)
                    self.assertEqual(decoded.crc_status, "passed" if include_crc else "absent")

    def test_serializes_the_approved_layout_and_crc(self):
        metadata_bytes = b'{"symbol_count":3,"codebook":[["A","0"],["B","1"]]}'
        header = b"ITF1\x01\x02\x01\x00" + pack(">II", len(metadata_bytes), 3)
        body = header + metadata_bytes + b"\xa0"
        expected = body + pack(">I", crc32(body))
        self.assertEqual(serialize_frame(CodecID.HUFFMAN, _text_metadata("101"), "101"), expected)
        self.assertEqual(parse_frame(expected).payload_bits, "101")

    def test_text_is_recovered_from_received_bytes_only(self):
        text = "\u0645\u0631\u062d\u0628\u064b\u0627\r\n English e\u0301 \U0001f642"

        def send(codec, algorithm):
            encoded = encode_text(text, algorithm)
            metadata = {"symbol_count": encoded.symbol_count, "codebook": list(encoded.codebook.items())}
            return serialize_frame(codec, metadata, encoded.encoded_bits)

        for codec, algorithm in ((CodecID.SHANNON_FANO, "shannon-fano"), (CodecID.HUFFMAN, "huffman")):
            with self.subTest(codec=codec):
                wire = send(codec, algorithm)
                metadata_size = unpack_from(">I", wire, 8)[0]
                self.assertIn("\u0645".encode("utf-8"), wire[16:16 + metadata_size])
                received = parse_frame(wire)
                self.assertEqual(received.codec_id, codec)
                decoded = decode_text(
                    received.payload_bits, dict(received.metadata["codebook"]), received.metadata["symbol_count"],
                )
                self.assertEqual(decoded, text)

    def test_image_metadata_and_payload_round_trip(self):
        metadata = _image_metadata()
        received = parse_frame(serialize_frame(CodecID.IMAGE, metadata, "1010"))
        self.assertEqual(received.codec_id, CodecID.IMAGE)
        self.assertEqual(received.metadata, metadata)
        self.assertEqual(received.payload_bits, "1010")

    def test_detects_corruption_in_metadata_payload_and_crc(self):
        wire = serialize_frame(CodecID.HUFFMAN, _text_metadata("010"), "010")
        for offset in (16, len(wire) - 5, len(wire) - 1):
            corrupt = bytearray(wire)
            corrupt[offset] ^= 0x80
            with self.subTest(offset=offset), self.assertRaises(CRCError):
                parse_frame(bytes(corrupt))

    def test_detects_crc_mismatch_when_header_changes_to_another_supported_codec(self):
        metadata = _text_metadata("010")
        wire = serialize_frame(CodecID.HUFFMAN, metadata, "010")
        changed = wire[:5] + bytes([CodecID.SHANNON_FANO]) + wire[6:]
        with self.assertRaises(CRCError):
            parse_frame(changed)
        repaired_wire = changed[:-4] + pack(">I", crc32(changed[:-4]))
        self.assertEqual(parse_frame(repaired_wire).codec_id, CodecID.SHANNON_FANO)

    def test_rejects_nonzero_padding_even_with_valid_crc(self):
        wire = serialize_frame(CodecID.HUFFMAN, _text_metadata("0"), "0")
        body = wire[:-5] + b"\x01"
        with self.assertRaisesRegex(FrameError, "padding"):
            parse_frame(body + pack(">I", crc32(body)))

    def test_rejects_truncation_in_each_field_and_extra_bytes(self):
        wire = serialize_frame(CodecID.HUFFMAN, _text_metadata("010"), "010")
        for truncated in (b"", wire[:15], wire[:17], wire[:-5], wire[:-4], wire[:-1]):
            with self.subTest(length=len(truncated)), self.assertRaisesRegex(FrameError, "[Tt]runcated"):
                parse_frame(truncated)
        with self.assertRaisesRegex(FrameError, "extra bytes"):
            parse_frame(wire + b"\x00")

    def test_rejects_invalid_magic_version_codec_flags_and_reserved_byte(self):
        wire = serialize_frame(CodecID.HUFFMAN, _text_metadata("0"), "0", include_crc=False)
        for offset, value, message in ((0, 0, "magic"), (4, 2, "version"), (5, 5, "codec"),
                                       (6, 2, "flags"), (7, 1, "reserved")):
            corrupt = wire[:offset] + bytes([value]) + wire[offset + 1:]
            with self.subTest(offset=offset), self.assertRaisesRegex(FrameError, message):
                parse_frame(corrupt)
        with self.assertRaisesRegex(FrameError, "codec"):
            serialize_frame(True, _text_metadata("0"), "0")

    def test_rejects_inconsistent_and_oversized_header_lengths(self):
        wire = serialize_frame(CodecID.HUFFMAN, _text_metadata("0"), "0", include_crc=False)
        metadata_size = unpack_from(">I", wire, 8)[0]
        for offset, value, message in ((8, metadata_size + 1, "length"), (12, 9, "length"),
                                       (8, 0xFFFFFFFF, "limit"), (12, 0xFFFFFFFF, "limit")):
            corrupt = wire[:offset] + pack(">I", value) + wire[offset + 4:]
            with self.subTest(offset=offset, value=value), self.assertRaisesRegex(FrameError, message):
                parse_frame(corrupt)

    def test_enforces_configurable_frame_limit(self):
        wire = serialize_frame(CodecID.HUFFMAN, _text_metadata("0"), "0")
        self.assertEqual(parse_frame(wire, max_frame_bytes=len(wire)).payload_bits, "0")
        with self.assertRaisesRegex(FrameError, "configured limit"):
            parse_frame(wire, max_frame_bytes=len(wire) - 1)
        with self.assertRaisesRegex(FrameError, "configured limit"):
            serialize_frame(CodecID.HUFFMAN, _text_metadata("0"), "0", max_frame_bytes=len(wire) - 1)

    def test_parser_and_serializer_enforce_prefix_limits(self):
        metadata = {"symbol_count": 2, "codebook": [["A", "000"], ["B", "001"]]}
        wire = serialize_frame(CodecID.HUFFMAN, metadata, "000001")
        for limits, message in ((PrefixLimits(max_symbols=1), "symbols"),
                                (PrefixLimits(max_codeword_bits=2), "Codeword"),
                                (PrefixLimits(max_trie_nodes=6), "node estimate")):
            with self.subTest(limits=limits):
                with self.assertRaisesRegex(FrameError, message):
                    parse_frame(wire, prefix_limits=limits)
                with self.assertRaisesRegex(FrameError, message):
                    serialize_frame(CodecID.HUFFMAN, metadata, "000001", prefix_limits=limits)

    def test_rejects_overlong_codewords_in_a_frame_under_the_byte_limit(self):
        word = "0" * 4097
        metadata = {"symbol_count": 2, "codebook": [["A", word], ["B", "1"]]}
        bits = word + "1"
        wire = _wire_frame(json.dumps(metadata).encode("utf-8"), pack_payload_bits(bits), len(bits))
        self.assertLess(len(wire), DEFAULT_MAX_FRAME_BYTES)
        with self.assertRaisesRegex(FrameError, "4096 bits"):
            parse_frame(wire)

    def test_rejects_invalid_utf8_json_and_duplicate_json_keys(self):
        cases = ((b"\xff", "UTF-8 JSON"), (b"{", "UTF-8 JSON"), (b"[]", "JSON object"),
                 (b'{"symbol_count":0,"symbol_count":1,"codebook":[["A","0"]]}', "Duplicate key"))
        for metadata, message in cases:
            with self.subTest(metadata=metadata), self.assertRaisesRegex(FrameError, message):
                parse_frame(_wire_frame(metadata))

    def test_rejects_malformed_text_metadata(self):
        cases = (
            ({"codebook": []}, "requires symbol_count"),
            ({"symbol_count": True, "codebook": [["A", "0"]]}, "symbol count"),
            ({"symbol_count": 4, "codebook": [["A", "0"]]}, "symbol count"),
            ({"symbol_count": 0, "codebook": []}, "Empty text"),
            ({"symbol_count": 2, "codebook": []}, "requires a codebook"),
            ({"symbol_count": 2, "codebook": [["\ud800", "0"]]}, "Unicode scalar"),
            ({"symbol_count": 2, "codebook": [["A", "1"]]}, "singleton"),
            ({"symbol_count": 2, "codebook": [["A", "0"], ["A", "1"]]}, "Duplicate symbol"),
            ({"symbol_count": 2, "codebook": [["A", "0"], ["B", "0"]]}, "prefix-free"),
            ({"symbol_count": 2, "codebook": [["A", "0"], ["B", "01"]]}, "prefix-free"),
            ({"symbol_count": 2, "codebook": [["A", "0"], ["B", "2"]]}, "binary"),
        )
        for metadata, message in cases:
            raw_metadata = json.dumps(metadata).encode("utf-8")
            with self.subTest(metadata=metadata), self.assertRaisesRegex(FrameError, message):
                parse_frame(_wire_frame(raw_metadata, bit_length=3))

    def test_rejects_invalid_image_dimensions_tables_and_run_pairs(self):
        for field, value, message in (("width", 0, "width"), ("height", 2_000_000, "pixel"),
                                       ("quantization_tables", [[]], "8x8"),
                                       ("codebook", [[[65, 0], "0"]], "count")):
            metadata = _image_metadata()
            metadata[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(FrameError, message):
                parse_frame(_wire_frame(json.dumps(metadata).encode("utf-8"), bit_length=2, codec=3))

    def test_image_run_count_bounds_include_a_whole_zero_block(self):
        metadata = _image_metadata()
        for count in (1, 64):
            metadata["codebook"] = [[[count, 0], "0"]]
            with self.subTest(count=count):
                received = parse_frame(serialize_frame(CodecID.IMAGE, metadata, "0"))
                self.assertEqual(received.metadata["codebook"], metadata["codebook"])
        for count in (-1, 0, 65, True):
            metadata["codebook"] = [[[count, 0], "0"]]
            with self.subTest(count=count), self.assertRaisesRegex(FrameError, "count from 1 to 64"):
                parse_frame(_wire_frame(json.dumps(metadata).encode("utf-8"), codec=3))

    def test_quantized_coefficient_bounds_are_inclusive(self):
        metadata = _image_metadata()
        metadata["quantization_tables"] = [[[1] * 8 for _ in range(8)] for _ in range(2)]
        # The transmitted DC is a difference against the previous block, so the
        # accepted range spans two DC values: 1016 - (-1024) = 2040.
        for value in (-2040, -1024, -1023, 1019, 1020, 2040):
            metadata["codebook"] = [[[64, value], "0"]]
            with self.subTest(coefficient=value):
                received = parse_frame(serialize_frame(CodecID.IMAGE, metadata, "0"))
                self.assertEqual(received.metadata["codebook"], metadata["codebook"])
        for value in (-2041, 2041, True, 1.5):
            metadata["codebook"] = [[[64, value], "0"]]
            with self.subTest(coefficient=value):
                with self.assertRaisesRegex(FrameError,
                                            "coefficient must be an integer from -2040 to 2040"):
                    parse_frame(_wire_frame(json.dumps(metadata).encode("utf-8"), codec=3))
                with self.assertRaises(FrameError):
                    serialize_frame(CodecID.IMAGE, metadata, "0")


if __name__ == "__main__":
    unittest.main()

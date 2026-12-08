"""Synthetic examples for the educational image source codec."""

import base64
import copy
import hashlib
import math
import unittest
import zlib

import numpy as np

from infotheory import image_codec as codec
from infotheory.frame import CodecID, parse_frame, serialize_frame
from infotheory.prefix import decode_prefix


# Byte-for-byte capture of a version 1 image frame written by the untouched
# delivered code (tag code-freeze-v1), zlib-compressed and base64-encoded.
_V1_FRAME = (
    "eNq1kb1OAkEUhSE0xtLC3qkvce7s7vxQaKexobLbEAJCZKNhY1xDgvFtKCwtfAjfQxNr38B7d35E"
    "rCULYb5z7rlnsheXZ9jtdTudTm9FP5tHsZhX14tGDDIQq2rWLMQgB3H3MFk21XrSVPVy3Eymt/N7"
    "MSjLEjUgAkqgPyqHXEKBoHEEJSrgJwd0oDQUFjSJBSvEsq0BA9pBoYNiQClQjnOsAStBK1Ys48yQ"
    "D7SlhY6+GRhDGsVkBUWDzsFyGUqhBY7ncsfUWM7iAVRkUFRXckejyAWuAEeR3FbK1uXciNSSuvBe"
    "amkIpSfUQb6W1jsKufm2v7BXKETvYq/8Yf+i0JXEVT2bT+v6xr876Ct6H0K2H9HeGPoYEUaioycR"
    "tuD2UB5Aciiewa3U9hxl2SbGE/r8eMx8FsbZkJ2GbXv+yUYMIOX5ehgSlN/OAAPg/Yixv2obYAzI"
    "gh9jpTyCuNOGgLRSRhBLYwLeob2DS3qHxgTIMXraO3w+Ot8fHg9fD97eTz/Hm+VGvKy/Tj6+AXO4"
    "1Ng="
)

class ImageCodecTests(unittest.TestCase):
    def test_color_primaries_and_inverse(self):
        rgb = (np.eye(3) * 255).astype(np.uint8)
        channels = codec.rgb_to_ycbcr(rgb)
        np.testing.assert_allclose(channels[:, 0], [76.245, 149.685, 29.07])
        np.testing.assert_allclose(channels[0], [76.245, 84.97232, 255], atol=.001)
        np.testing.assert_allclose(codec.ycbcr_to_rgb(channels), rgb, atol=1)

    def test_dct_normalization_and_inverse(self):
        dc = codec.dct(np.full((8, 8), -128.0))
        expected = np.zeros((8, 8))
        expected[0, 0] = -1024
        np.testing.assert_allclose(dc, expected, atol=1e-11)
        block = np.arange(64).reshape(8, 8) - 32
        transformed = codec.dct(block)
        self.assertAlmostEqual(np.sum(block**2), np.sum(transformed**2))
        np.testing.assert_allclose(codec.idct(transformed), block, atol=1e-12)

    def test_quantization_scaling_and_ties(self):
        np.testing.assert_equal(codec.quantization_tables(100), 1)
        np.testing.assert_equal(codec.quantization_tables(1), 255)
        self.assertEqual(codec.quantization_tables(25)[0, 0, 0], 32)
        self.assertEqual(codec.quantization_tables(50)[1, 0, 1], 18)
        q = codec.quantize(np.array([-5., -3., 3., 5.]), 2)
        np.testing.assert_equal(q, [-2, -2, 2, 2])
        np.testing.assert_equal(codec.dequantize(q, 2), [-4, -4, 4, 4])

    def test_quantization_preserves_values_on_either_side_of_ties(self):
        coefficients = np.array([-24 - 1e-10, -24 + 1e-10, 24 - 1e-10, 24 + 1e-10])
        np.testing.assert_array_equal(codec.quantize(coefficients, 16), [-2, -1, 1, 2])

    def test_grayscale_dc_ties_through_frame_round_trip(self):
        for gray, expected_dc in [(125, -2), (127, 0), (131, 2)]:
            with self.subTest(gray=gray):
                rgb = np.full((8, 8, 3), gray, np.uint8)
                encoded = codec.encode_image(rgb, quality=50)
                decoded = codec.decode_image(encoded.frame_bytes)
                expected = np.zeros((8, 8), dtype=np.int16)
                expected[0, 0] = expected_dc
                np.testing.assert_array_equal(decoded.first_blocks[0], expected)
                np.testing.assert_array_equal(encoded.inspect_block(0, 0, 0)["quantized"], expected)

    def test_zero_block_singleton(self):
        rgb = np.full((8, 8, 3), 128, np.uint8)
        result = codec.encode_image(rgb)
        self.assertEqual(result.codebook, {(64, 0): "0"})
        self.assertEqual(result.payload_bits, "000")
        decoded = codec.decode_image(result.frame_bytes)
        self.assertEqual(codec.image_quality(rgb, decoded.rgb), (0, math.inf))
        for q in decoded.first_blocks:
            np.testing.assert_equal(q, 0)

    def test_zigzag_and_rle_inverse(self):
        block = np.arange(64).reshape(8, 8) - 20
        pairs = list(codec._runs(block))
        self.assertEqual(pairs[:6], [(1, n-20) for n in (0, 1, 8, 16, 9, 2)])
        np.testing.assert_equal(codec._read_block(iter(pairs)), block)

    def test_long_zero_runs_and_signed_coefficients_in_frame(self):
        block = np.zeros((8, 8), dtype=np.int16)
        block[0, 0], block[7, 7] = 5, -3
        pairs = [(1, 5), (62, 0), (1, -3)]
        self.assertEqual(list(codec._runs(block)), pairs)
        self.assertEqual(list(codec._runs(np.zeros_like(block))), [(64, 0)])
        metadata = {
            "height": 8,
            "width": 8,
            "quantization_tables": codec.quantization_tables(100).tolist(),
            "codebook": [[[1, 5], "00"], [[62, 0], "01"], [[1, -3], "10"], [[64, 0], "11"]],
        }
        decoded = codec.decode_image(serialize_frame(CodecID.IMAGE, metadata, "0001101111"))
        np.testing.assert_array_equal(decoded.first_blocks[0], block)
        for reconstructed in decoded.first_blocks[1:]:
            np.testing.assert_array_equal(reconstructed, np.zeros_like(block))

    def test_checkerboard_preserves_ac_coefficients(self):
        checker = (255 * (np.indices((8, 8)).sum(axis=0) % 2)).astype(np.uint8)
        rgb = np.repeat(checker[..., None], 3, axis=2)
        encoded = codec.encode_image(rgb, quality=100)
        decoded = codec.decode_image(encoded.frame_bytes)
        luma = decoded.first_blocks[0]
        self.assertGreater(abs(int(luma[7, 7])), 800)
        self.assertEqual(np.count_nonzero(luma[::2, :]), 1)  # DC only on even rows.
        for component, block in enumerate(decoded.first_blocks):
            expected = encoded.inspect_block(component, 0, 0)["quantized"]
            np.testing.assert_array_equal(block, expected)
        mse, _ = codec.image_quality(rgb, decoded.rgb)
        self.assertLess(mse, 1)

    def test_dimensions_order_padding_and_frame(self):
        for h, w in [(1, 1), (1, 17), (9, 1), (16, 16), (13, 19)]:
            with self.subTest(shape=(h, w)):
                rgb = np.random.default_rng(42).integers(256, size=(h,w,3), dtype=np.uint8)
                result = codec.encode_image(rgb, 100)
                frame = parse_frame(result.frame_bytes)
                self.assertEqual(frame.codec_id, CodecID.IMAGE)
                self.assertEqual(frame.payload_bits, result.payload_bits)
                decoded = codec.decode_image(result.frame_bytes)
                self.assertEqual(decoded.rgb.shape, rgb.shape)
                mse, _ = codec.image_quality(rgb, decoded.rgb)
                self.assertLess(mse, 2)
                pairs = iter(decode_prefix(frame.payload_bits, result.codebook))
                for component in range(3):
                    for y in range((h+7)//8):
                        for x in range((w+7)//8):
                            diag = result.inspect_block(component, y, x)
                            q = codec._read_block(pairs)
                            np.testing.assert_equal(q, diag["quantized"])
                            if x == y == 0:
                                np.testing.assert_equal(q, decoded.first_blocks[component])
                            self.assertTrue(np.all((q >= -1024) & (q <= 1020)))
                            self.assertAlmostEqual(diag["shifted"][-1,-1],
                                result.channels[min(y*8+7,h-1),min(x*8+7,w-1),component] - 128)
                self.assertIsNone(next(pairs, None))

    def test_extreme_dc_and_determinism(self):
        rgb = np.zeros((8, 16, 3), np.uint8)
        rgb[:, 8:] = 255
        result = codec.encode_image(rgb, 100)
        self.assertEqual(result.inspect_block(0,0,0)["quantized"][0,0], -1024)
        self.assertEqual(result.inspect_block(0,0,1)["quantized"][0,0], 1016)
        self.assertEqual(result.frame_bytes, codec.encode_image(rgb, 100).frame_bytes)

    def test_invalid_images_quality_and_limits(self):
        for shape, dtype in [((0,2,3),np.uint8), ((8,8),np.uint8),
                             ((8,8,4),np.uint8), ((8,8,3),float)]:
            with self.assertRaises(ValueError):
                codec.encode_image(np.zeros(shape, dtype))
        rgb = np.zeros((8,8,3), np.uint8)
        for quality in (False, 0, 101, 50.5):
            with self.assertRaises(ValueError):
                codec.encode_image(rgb, quality)
        for limits in [dict(max_image_pixels=63), dict(max_frame_bytes=1)]:
            with self.assertRaises(ValueError):
                codec.encode_image(rgb, **limits)

    def test_malformed_source_with_valid_crc(self):
        result = codec.encode_image(np.full((8,8,3),128,np.uint8))
        for count, bits in [(64,"00"), (64,"0000"), (63,"0000"), (32,"000000")]:
            with self.subTest(count=count, bits=bits):
                metadata = copy.deepcopy(result.metadata)
                metadata["codebook"][0][0][0] = count
                frame = serialize_frame(CodecID.IMAGE, metadata, bits)
                with self.assertRaises(ValueError):
                    codec.decode_image(frame)
        with self.assertRaises(ValueError):
            codec.decode_image(result.frame_bytes[:-1])

    def test_jpeg_style_entropy_round_trip(self):
        for predictor in ("prev", "above"):
            for shape in [(1, 1), (8, 8), (9, 17), (16, 16), (65, 97)]:
                with self.subTest(predictor=predictor, shape=shape):
                    rgb = np.random.default_rng(11).integers(256, size=(*shape, 3), dtype=np.uint8)
                    plain = codec.encode_image(rgb, 100)
                    jpeg = codec.encode_image(rgb, 100, dc_predictor=predictor)
                    frame = parse_frame(jpeg.frame_bytes)
                    self.assertEqual(frame.codec_id, CodecID.IMAGE)
                    self.assertEqual(frame.payload_bits, jpeg.payload_bits)
                    self.assertEqual(frame.metadata["dc_predictor"], predictor)
                    np.testing.assert_array_equal(codec.decode_image(jpeg.frame_bytes).rgb,
                                                  codec.decode_image(plain.frame_bytes).rgb)

    def test_jpeg_style_frame_rejects_damaged_payloads(self):
        rgb = np.random.default_rng(3).integers(256, size=(16, 16, 3), dtype=np.uint8)
        encoded = codec.encode_image(rgb, 100, dc_predictor="prev")
        for bits in (encoded.payload_bits[:-1], encoded.payload_bits + "0"):
            with self.subTest(bits=len(bits)):
                frame = serialize_frame(CodecID.IMAGE, encoded.metadata, bits, version=2)
                with self.assertRaises(ValueError):
                    codec.decode_image(frame)
        metadata = copy.deepcopy(encoded.metadata)
        metadata["ac_codebook"] = [entry for entry in metadata["ac_codebook"] if entry[0] != [0, 0]]
        with self.assertRaises(ValueError):
            serialize_frame(CodecID.IMAGE, metadata, encoded.payload_bits, version=2)
        with self.assertRaises(ValueError):
            serialize_frame(CodecID.IMAGE, encoded.metadata, encoded.payload_bits)

    def test_rejects_runs_beyond_dimension_limit(self):
        zero = codec.encode_image(np.full((8, 8, 3), 128, np.uint8))
        limit = 3 * 64
        with self.assertRaisesRegex(ValueError, "maximum run count"):
            codec.decode_image(serialize_frame(CodecID.IMAGE, zero.metadata, "0" * (limit + 1)))

    def test_padded_image_run_limit_is_enforced_incrementally(self):
        padded = codec.encode_image(np.full((9, 17, 3), 128, np.uint8))
        # Two block rows by three columns per component, with 64 runs each.
        limit = 1152
        metadata = {**padded.metadata, "codebook": [[[1, 0], "0"], [[1, 1], "10"]]}
        bits = "010" * (limit // 2)
        decoded = codec.decode_image(serialize_frame(CodecID.IMAGE, metadata, bits))
        self.assertEqual(decoded.rgb.shape, (9, 17, 3))
        # Both payloads fit the preliminary bit bound. An invalid prefix after
        # the extra run must not be reached by the incremental decoder.
        for suffix in ("0", "011"):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "maximum decoded symbol count"):
                codec.decode_image(serialize_frame(CodecID.IMAGE, metadata, bits + suffix))

    def test_rejects_invalid_and_incomplete_codewords(self):
        zero = codec.encode_image(np.full((8, 8, 3), 128, np.uint8))
        metadata = {**zero.metadata, "codebook": [[[64, 0], "0"], [[64, 1], "10"]]}
        for suffix, message in [("11", "invalid codeword prefix"), ("1", "incomplete codeword")]:
            with self.subTest(suffix=suffix):
                frame = serialize_frame(CodecID.IMAGE, metadata, "000" + suffix)
                with self.assertRaisesRegex(ValueError, message):
                    codec.decode_image(frame)

    def test_version_one_frame_from_the_delivered_version_still_decodes(self):
        # A frame already written by the untouched delivered code must keep
        # decoding to exactly the same pixels after the version 2 additions.
        frame = zlib.decompress(base64.b64decode(_V1_FRAME))
        self.assertEqual(frame[:5], b"ITF1\x01")
        decoded = codec.decode_image(frame)
        self.assertEqual(decoded.rgb.shape, (3, 4, 3))
        self.assertEqual(hashlib.sha256(decoded.rgb.tobytes()).hexdigest(),
                         "faa04a0857ddb13c8c908a9d651c937272238b9b747383426d834709aecc3558")

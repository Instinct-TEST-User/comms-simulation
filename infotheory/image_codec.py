"""Educational 4:4:4 JPEG-style source coding for uint8 RGB arrays."""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import inf, log10

import numpy as np

from .frame import (CodecID, DEFAULT_MAX_FRAME_BYTES, DEFAULT_MAX_IMAGE_PIXELS, SourceFrame,
                    parse_frame, serialize_frame)
from .prefix import (PrefixDecodeError, PrefixReader, build_huffman_codebook, iter_decode_prefix)


class ImageDecodeError(ValueError):
    """The received image payload cannot be reconstructed as image blocks."""


_COLOR = np.array([[.299, .587, .114], [-.168736, -.331264, .5],
                   [.5, -.418688, -.081312]])
_INVERSE_COLOR = np.linalg.inv(_COLOR)
_OFFSET = np.array([0, 128, 128])
_n = np.arange(8)
_B = np.cos(np.pi * _n[:, None] * (2 * _n + 1) / 16) / 2
_B[0] = 1 / np.sqrt(8)

_Y = np.array([
    [16,11,10,16,24,40,51,61], [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56], [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77], [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101], [72,92,95,98,112,100,103,99]])
_C = np.full((8, 8), 99)
_C[:4, :5] = [[17,18,24,47,99], [18,21,26,66,99],
              [24,26,56,99,99], [47,66,99,99,99]]
# Sort diagonals by row, reversing even-numbered diagonals.
_Z = tuple(np.array(axis) for axis in zip(*sorted(
    np.ndindex(8, 8), key=lambda p: (sum(p), p[0] if sum(p) % 2 else -p[0]))))

# JPEG size categories: a difference of up to 11 bits, an AC coefficient of up to 10.
DC_SIZE_LIMIT = 11
AC_SIZE_LIMIT = 10
EOB = (0, 0)
ZRL = (15, 0)


def rgb_to_ycbcr(rgb):
    """Convert RGB to floating-point full-resolution Y, Cb and Cr."""
    return np.clip(rgb @ _COLOR.T + _OFFSET, 0, 255)


def ycbcr_to_rgb(channels):
    """Apply the inverse color matrix, then round and saturate to uint8."""
    return np.clip(np.rint((channels - _OFFSET) @ _INVERSE_COLOR.T), 0, 255).astype(np.uint8)


def quantization_tables(quality=50):
    """Return the effective luminance and shared chrominance tables."""
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError("Quality must be an integer from 1 to 100.")
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((np.stack((_Y, _C)) * scale + 50) / 100), 1, 255).astype(int)


def dct(block):
    """Orthonormal forward DCT-II of level-shifted 8x8 blocks."""
    return _B @ block @ _B.T


def idct(coefficients):
    """Invert the orthonormal block transform."""
    return _B.T @ coefficients @ _B


def quantize(coefficients, table):
    """Round to nearest integer, with even ties."""
    scaled = coefficients / table
    half = np.floor(scaled) + 0.5
    # Allow a few dozen float64 rounding steps for color conversion and the
    # two 8-term DCT products. The block norm is at most 1024, and dividing
    # by the quantization table scales the absolute error by the same factor.
    tolerance = 32 * np.finfo(np.float64).eps * 1024 / table
    scaled = np.where(np.abs(scaled - half) <= tolerance, half, scaled)
    return np.rint(scaled).astype(np.int16)


def dequantize(block, table):
    """Restore coefficient scale before the inverse transform."""
    return block.astype(float) * table


def _runs(block):
    for value, group in groupby(block[_Z].tolist()):
        yield (sum(1 for _ in group), value)


def _read_block(symbols):
    """Expand maximal runs without crossing a block boundary and undo zigzag."""
    values = []
    while len(values) < 64:
        pair = next(symbols, None)
        if pair is None:
            raise ImageDecodeError("Truncated image block.")
        count, value = pair  # Frame validation checked both integer ranges.
        if len(values) + count > 64:
            raise ImageDecodeError("Run exceeds image block boundary.")
        if values and values[-1] == value:
            raise ImageDecodeError("Adjacent equal runs in an image block.")
        values.extend([value] * count)
    block = np.empty((8, 8), dtype=np.int16)
    block[_Z] = values
    return block


def size_category(value):
    """JPEG size category: the number of bits needed to hold the magnitude."""
    return int(abs(value)).bit_length()


def _value_bits(value, size):
    """JPEG additional bits: nonnegative values count up, negative values count down."""
    if size == 0:
        return ""
    return format(value if value >= 0 else value + (1 << size) - 1, f"0{size}b")


def _read_value(bits, index, size):
    """Read one additional-bits field and undo the JPEG sign folding."""
    if size == 0:
        return 0, index
    end = index + size
    if end > len(bits):
        raise ImageDecodeError("Truncated coefficient value bits.")
    value = int(bits[index:end], 2)
    if value < 1 << (size - 1):
        value -= (1 << size) - 1
    return value, end


def _block_tokens(block, predictor):
    """Yield (table, symbol, additional bits) for one block, JPEG style."""
    difference = int(block[0, 0]) - predictor
    size = size_category(difference)
    yield "dc", size, _value_bits(difference, size)
    run = 0
    for value in block[_Z][1:].tolist():
        if value == 0:
            run += 1
            continue
        while run >= 16:
            yield "ac", ZRL, ""
            run -= 16
        size = size_category(value)
        yield "ac", (run, size), _value_bits(value, size)
        run = 0
    if run:
        yield "ac", EOB, ""


def _read_block_jpeg(bits, index, dc_reader, ac_reader, predictor):
    """Read one JPEG-style block: DC difference then (run, size) AC symbols."""
    size, index = dc_reader.read(bits, index)
    difference, index = _read_value(bits, index, size)
    dc = predictor + difference
    if not -1024 <= dc <= 1020:
        raise ImageDecodeError("DC coefficient outside the physical range.")
    values = [dc]
    while len(values) < 64:
        symbol, index = ac_reader.read(bits, index)
        if symbol == EOB:
            values.extend([0] * (64 - len(values)))
            break
        if symbol == ZRL:
            if len(values) + 16 > 64:
                raise ImageDecodeError("Zero run exceeds image block boundary.")
            values.extend([0] * 16)
            continue
        run, size = symbol
        value, index = _read_value(bits, index, size)
        if not -1020 <= value <= 1020:
            raise ImageDecodeError("AC coefficient outside the physical range.")
        if len(values) + run + 1 > 64:
            raise ImageDecodeError("Run exceeds image block boundary.")
        values.extend([0] * run)
        values.append(value)
    block = np.empty((8, 8), dtype=np.int16)
    block[_Z] = values
    return block, dc, index


@dataclass
class EncodedImage:
    """Source data and diagnostics. Block indices are zero-based raster indices."""
    original_rgb: np.ndarray
    channels: np.ndarray
    metadata: dict
    payload_bits: str
    frame_bytes: bytes
    codebook: dict
    dc_codebook: dict | None = None

    @property
    def level_shifted_channels(self):
        return self.channels - 128

    def inspect_block(self, component, row, column):
        """Return forward and inverse stages for one block on demand."""
        height, width = self.channels.shape[:2]
        if not (0 <= component < 3 and 0 <= row < (height+7)//8 and 0 <= column < (width+7)//8):
            raise ValueError("Block coordinates outside image.")
        plane = self.channels[row*8:row*8+8, column*8:column*8+8, component]
        block = np.pad(plane, ((0, 8-plane.shape[0]), (0, 8-plane.shape[1])), mode="edge") - 128
        table = np.array(self.metadata["quantization_tables"][int(component != 0)])
        transformed = dct(block)
        q = quantize(transformed, table)
        runs = list(_runs(q))
        restored = dequantize(q, table)
        stages = dict(shifted=block, dct=transformed, table=table, quantized=q,
                      zigzag=q[_Z], runs=runs,
                      dequantized=restored, reconstructed=idct(restored) + 128)
        if "dc_predictor" in self.metadata:
            # Version 2 codes DC differences and (run, size) pairs, so the
            # version 1 run words do not exist and must not be looked up.
            predictor = self._dc_predictor(component, row, column, self.metadata["dc_predictor"])
            tokens = list(_block_tokens(q, predictor))
            stages.update(predictor=predictor, tokens=tokens,
                          dc_difference=int(q[0, 0]) - predictor,
                          dc_symbol=tokens[0][1], dc_value_bits=tokens[0][2],
                          dc_word=self.dc_codebook[tokens[0][1]],
                          ac_words=[self.codebook[symbol] + extra
                                    for table, symbol, extra in tokens[1:]])
        else:
            stages["words"] = [self.codebook[r] for r in runs]
        return stages

    def _quantized_dc(self, component, row, column):
        height, width = self.channels.shape[:2]
        plane = self.channels[row*8:row*8+8, column*8:column*8+8, component]
        block = np.pad(plane, ((0, 8-plane.shape[0]), (0, 8-plane.shape[1])), mode="edge") - 128
        table = np.array(self.metadata["quantization_tables"][int(component != 0)])
        return int(quantize(dct(block), table)[0, 0])

    def _dc_predictor(self, component, row, column, mode):
        """Predictor used for one block, matching the encoder's block order."""
        if mode == "above":
            return 0 if row == 0 else self._quantized_dc(component, row - 1, column)
        if row == 0 and column == 0:
            return 0
        if column:
            return self._quantized_dc(component, row, column - 1)
        return self._quantized_dc(component, row - 1, (self.channels.shape[1] + 7) // 8 - 1)

    @property
    def statistics(self):
        raw_bits = self.original_rgb.size * 8
        return dict(rgb_bits=raw_bits, payload_bits=len(self.payload_bits),
                    frame_bits=len(self.frame_bytes)*8, payload_ratio=raw_bits/len(self.payload_bits))


def _rows_for_component(channels, tables, component):
    """Pad and transform one strip at a time to bound temporary storage."""
    height, width = channels.shape[:2]
    table = tables[int(component != 0)]
    for y in range(0, height, 8):
        strip = channels[y:y+8, :, component]
        strip = np.pad(strip, ((0, 8-len(strip)), (0, -width % 8)), mode="edge")
        blocks = strip.reshape(8, -1, 8).transpose(1, 0, 2)
        yield y, quantize(dct(blocks - 128), table)


def _run_stream(channels, tables):
    """Version 1 symbols: maximal runs over all 64 zigzag coefficients."""
    for component in range(3):
        for _, row in _rows_for_component(channels, tables, component):
            for block in row:
                yield from _runs(block)


def _token_stream(channels, tables, dc_predictor):
    """Version 2 tokens: a DC difference per block, then (run, size) AC symbols."""
    for component in range(3):
        above = None
        previous_dc = 0
        for y, row in _rows_for_component(channels, tables, component):
            if dc_predictor == "above" and (y == 0 or above is None or len(above) != len(row)):
                above = [0] * len(row)
            for index, block in enumerate(row):
                predictor = above[index] if dc_predictor == "above" else previous_dc
                yield from _block_tokens(block, predictor)
                previous_dc = int(block[0, 0])
                if dc_predictor == "above":
                    above[index] = previous_dc


def encode_image(rgb, quality=50, *, dc_predictor=None,
                 max_image_pixels=DEFAULT_MAX_IMAGE_PIXELS,
                 max_frame_bytes=DEFAULT_MAX_FRAME_BYTES):
    """Encode an RGB array, retaining selected-block diagnostics on demand."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("Expected a nonempty height x width x 3 uint8 RGB array.")
    if dc_predictor not in (None, "prev", "above"):
        raise ValueError("DC predictor must be None, 'prev' or 'above'.")
    height, width = rgb.shape[:2]
    if type(max_image_pixels) is not int or height * width > max_image_pixels:
        raise ValueError("Image exceeds pixel limit or limit is invalid.")
    if type(max_frame_bytes) is not int or max_frame_bytes < 1:
        raise ValueError("Frame limit must be a positive integer.")
    tables = quantization_tables(quality)
    rgb = rgb.copy()
    channels = rgb_to_ycbcr(rgb)

    if dc_predictor is None:
        frequencies = Counter()
        for symbol in _run_stream(channels, tables):
            frequencies[symbol] += 1
        codebook = build_huffman_codebook(frequencies)
        if sum(n * len(codebook[r]) for r, n in frequencies.items()) > max_frame_bytes * 8:
            raise ValueError("Image payload exceeds frame byte limit.")
        # Repeat the transform to avoid retaining all run tuples or coefficient blocks.
        bits = "".join(codebook[symbol] for symbol in _run_stream(channels, tables))
        metadata = dict(height=height, width=width, quantization_tables=tables.tolist(),
                        codebook=[[list(r), codebook[r]] for r in sorted(codebook)])
        frame = serialize_frame(CodecID.IMAGE, metadata, bits, max_frame_bytes=max_frame_bytes,
                                max_image_pixels=max_image_pixels)
        return EncodedImage(rgb, channels, metadata, bits, frame, codebook)

    dc_frequencies, ac_frequencies = Counter(), Counter()
    for table, symbol, _ in _token_stream(channels, tables, dc_predictor):
        (dc_frequencies if table == "dc" else ac_frequencies)[symbol] += 1
    # A block whose last coefficient is nonzero never emits an end-of-block
    # symbol, so the table must still carry one: the decoder and the frame
    # validator both require it to exist.
    ac_frequencies[EOB] += 1
    dc_codebook = build_huffman_codebook(dc_frequencies)
    ac_codebook = build_huffman_codebook(ac_frequencies)
    if sum(n * len(ac_codebook[s]) for s, n in ac_frequencies.items()) \
            + sum(n * len(dc_codebook[s]) for s, n in dc_frequencies.items()) > max_frame_bytes * 8:
        raise ValueError("Image payload exceeds frame byte limit.")
    bits = "".join(
        (dc_codebook if table == "dc" else ac_codebook)[symbol] + extra
        for table, symbol, extra in _token_stream(channels, tables, dc_predictor))
    metadata = dict(height=height, width=width, quantization_tables=tables.tolist(),
                    dc_predictor=dc_predictor,
                    dc_codebook=[[s, dc_codebook[s]] for s in sorted(dc_codebook)],
                    ac_codebook=[[list(s), ac_codebook[s]] for s in sorted(ac_codebook)])
    frame = serialize_frame(CodecID.IMAGE, metadata, bits, version=2,
                            max_frame_bytes=max_frame_bytes, max_image_pixels=max_image_pixels)
    return EncodedImage(rgb, channels, metadata, bits, frame, ac_codebook, dc_codebook)


@dataclass
class DecodedImage:
    """Reconstructed RGB and the first decoded quantized block of each component."""
    rgb: np.ndarray
    first_blocks: tuple


def decode_image(frame_bytes, *, max_image_pixels=DEFAULT_MAX_IMAGE_PIXELS,
                 max_frame_bytes=DEFAULT_MAX_FRAME_BYTES):
    """Recover RGB using only the received image frame and local resource limits."""
    frame = parse_frame(frame_bytes, max_frame_bytes=max_frame_bytes, max_image_pixels=max_image_pixels)
    return _decode_image_frame(frame)


def _decode_image_frame(frame: SourceFrame) -> DecodedImage:
    """Reconstruct an image from the validated result of parse_frame."""
    if frame.codec_id != CodecID.IMAGE:
        raise ImageDecodeError("Expected an image frame.")
    metadata = frame.metadata
    height, width = metadata["height"], metadata["width"]
    tables = np.array(metadata["quantization_tables"])
    # Each block covers 64 coefficients and each run covers at least one.
    block_count = 3 * ((height + 7) // 8) * ((width + 7) // 8)
    jpeg_style = "ac_codebook" in metadata
    channels = np.empty((height, width, 3))
    first = []
    if jpeg_style:
        dc_codebook = {symbol: word for symbol, word in metadata["dc_codebook"]}
        ac_codebook = {tuple(symbol): word for symbol, word in metadata["ac_codebook"]}
        # A block is at most 65 symbols plus 11 DC and 64 x 10 AC value bits.
        widest = max(max(len(w) for w in dc_codebook.values()),
                     max(len(w) for w in ac_codebook.values()))
        if len(frame.payload_bits) > block_count * (65 * widest + DC_SIZE_LIMIT + 64 * AC_SIZE_LIMIT):
            raise ImageDecodeError("Image payload exceeds the maximum size for its dimensions.")
        dc_reader = PrefixReader.from_codebook(dc_codebook)
        ac_reader = PrefixReader.from_codebook(ac_codebook)
        index = 0
        predictor_mode = metadata["dc_predictor"]
        for component in range(3):
            table = tables[int(component != 0)]
            above = [0] * ((width + 7) // 8)
            previous_dc = 0
            for y in range(0, height, 8):
                for x in range(0, width, 8):
                    column = x // 8
                    predictor = (above[column] if y else 0) if predictor_mode == "above" else previous_dc
                    q, previous_dc, index = _read_block_jpeg(frame.payload_bits, index,
                                                             dc_reader, ac_reader, predictor)
                    above[column] = previous_dc
                    if x == y == 0:
                        first.append(q)
                    region = channels[y:y+8, x:x+8, component]
                    region[:] = (idct(dequantize(q, table)) + 128)[:region.shape[0], :region.shape[1]]
        if index != len(frame.payload_bits):
            raise ImageDecodeError("Trailing bits after the final image block.")
        return DecodedImage(ycbcr_to_rgb(channels), tuple(first))

    max_runs = block_count * 64
    entries = metadata["codebook"]
    if len(frame.payload_bits) > max_runs * max(len(word) for _, word in entries):
        raise ImageDecodeError("Image payload exceeds the maximum run count for its dimensions.")
    codebook = {tuple(pair): word for pair, word in entries}
    symbols = iter_decode_prefix(frame.payload_bits, codebook, max_decoded_symbols=max_runs)
    for component in range(3):
        table = tables[int(component != 0)]
        for y in range(0, height, 8):
            for x in range(0, width, 8):
                q = _read_block(symbols)
                if x == y == 0:
                    first.append(q)
                region = channels[y:y+8, x:x+8, component]
                region[:] = (idct(dequantize(q, table)) + 128)[:region.shape[0], :region.shape[1]]
    if next(symbols, None) is not None:
        raise ImageDecodeError("Trailing runs after final image block.")
    return DecodedImage(ycbcr_to_rgb(channels), tuple(first))


def decode_image_frame_lenient(frame: SourceFrame) -> tuple[np.ndarray, str | None]:
    """Reconstruct every block the received runs allow, for a damage preview.

    Blocks that cannot be read keep a neutral value, so the picture shows where
    the channel damage landed instead of disappearing behind an error message.
    The result is never a valid reconstruction and must be shown as unverified.
    """
    if frame.codec_id != CodecID.IMAGE:
        raise ImageDecodeError("Expected an image frame.")
    metadata = frame.metadata
    height, width = metadata["height"], metadata["width"]
    tables = np.array(metadata["quantization_tables"])
    block_count = 3 * ((height + 7) // 8) * ((width + 7) // 8)
    channels = np.full((height, width, 3), 128.0)
    first = []
    damaged = 0
    if "ac_codebook" in metadata:
        dc_reader = PrefixReader.from_codebook({s: w for s, w in metadata["dc_codebook"]})
        ac_reader = PrefixReader.from_codebook({tuple(s): w for s, w in metadata["ac_codebook"]})
        index = 0
        predictor_mode = metadata["dc_predictor"]
        for component in range(3):
            table = tables[int(component != 0)]
            above = [0] * ((width + 7) // 8)
            previous_dc = 0
            for y in range(0, height, 8):
                for x in range(0, width, 8):
                    column = x // 8
                    predictor = (above[column] if y else 0) if predictor_mode == "above" else previous_dc
                    try:
                        q, previous_dc, index = _read_block_jpeg(frame.payload_bits, index,
                                                                 dc_reader, ac_reader, predictor)
                    except (ImageDecodeError, PrefixDecodeError):
                        damaged += 1
                        continue
                    above[column] = previous_dc
                    if x == y == 0:
                        first.append(q)
                    region = channels[y:y+8, x:x+8, component]
                    region[:] = (idct(dequantize(q, table)) + 128)[:region.shape[0], :region.shape[1]]
        note = None
        if damaged:
            note = f"{damaged} of {block_count} image blocks could not be read and are left neutral."
        return ycbcr_to_rgb(channels), note

    codebook = {tuple(pair): word for pair, word in metadata["codebook"]}
    symbols = iter_decode_prefix(frame.payload_bits, codebook, max_decoded_symbols=block_count * 64)
    for component in range(3):
        table = tables[int(component != 0)]
        for y in range(0, height, 8):
            for x in range(0, width, 8):
                try:
                    q = _read_block(symbols)
                except (ImageDecodeError, PrefixDecodeError):
                    # Keep going: a broken run costs one block, not the whole picture.
                    damaged += 1
                    continue
                if x == y == 0:
                    first.append(q)
                region = channels[y:y+8, x:x+8, component]
                region[:] = (idct(dequantize(q, table)) + 128)[:region.shape[0], :region.shape[1]]
    note = None
    if damaged:
        note = f"{damaged} of {block_count} image blocks could not be read and are left neutral."
    return ycbcr_to_rgb(channels), note


def image_quality(reference, reconstructed):
    """Return RGB MSE and PSNR in dB for equally sized RGB arrays."""
    if reference.shape != reconstructed.shape or not reference.size:
        raise ValueError("Image dimensions must match and be nonempty.")
    mse = float(np.mean((reference.astype(float) - reconstructed) ** 2))
    return mse, inf if mse == 0 else 10 * log10(255**2 / mse)

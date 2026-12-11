"""Educational 4:4:4 JPEG-style source coding for uint8 RGB arrays."""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import inf, log10

import numpy as np

from .frame import (CodecID, DEFAULT_MAX_FRAME_BYTES, DEFAULT_MAX_IMAGE_PIXELS, SourceFrame,
                    parse_frame, serialize_frame)
from .prefix import PrefixDecodeError, build_huffman_codebook, iter_decode_prefix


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


def _runs_from_values(values):
    """Maximal runs of one coefficient sequence, in the order given."""
    for value, group in groupby(values):
        yield (sum(1 for _ in group), value)


def _differential_values(block, previous_dc: int) -> list[int]:
    """The 64 values in zigzag order with the DC replaced by its difference.

    This is what the standard transmits: the first value of every block is the
    quantized DC minus the DC of the previous block of the same component.
    """
    values = [int(value) for value in block[_Z]]
    values[0] -= previous_dc
    return values


def _restore_dc(block, previous_dc: int) -> int:
    """Add the received difference to the running DC and return the new DC."""
    dc = int(block[0, 0]) + previous_dc
    block[0, 0] = np.int16(dc)
    return dc


def grid_from_zigzag(values):
    """Place 64 zigzag-ordered coefficients back into their 8x8 grid."""
    if len(values) != 64:
        raise ImageDecodeError("A block holds 64 coefficients in zigzag order.")
    block = np.empty((8, 8), dtype=np.int16)
    block[_Z] = [int(value) for value in values]
    return block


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


@dataclass(frozen=True, slots=True)
class BlockTrace:
    """Every forward stage of one 8x8 block, in the order the standard runs them."""

    component: int
    row: int
    column: int
    raw: np.ndarray
    shifted: np.ndarray
    dct: np.ndarray
    table: np.ndarray
    quantized: np.ndarray
    zigzag: tuple[int, ...]
    dc: int
    previous_dc: int
    dc_difference: int
    runs: tuple[tuple[int, int], ...]
    words: tuple[str, ...]
    bits: str


@dataclass(frozen=True, slots=True)
class DecodedBlockTrace:
    """Every inverse stage of one block, from received symbols to pixel values."""

    component: int
    row: int
    column: int
    pairs: tuple[tuple[int, int], ...]
    zigzag: tuple[int, ...]
    dc_difference: int
    previous_dc: int
    dc: int
    quantized: np.ndarray
    dequantized: np.ndarray
    inverse_dct: np.ndarray
    level_shifted: np.ndarray


@dataclass(frozen=True, slots=True)
class DecodedGridTrace:
    """The three component blocks at one grid position, plus the RGB they make."""

    row: int
    column: int
    blocks: tuple[DecodedBlockTrace, ...]
    rgb: np.ndarray
    decoded_blocks: int
    damaged_blocks: int
    note: str | None

    def block(self, component: int) -> DecodedBlockTrace:
        """Return the trace of one component at this grid position."""
        return self.blocks[component]


@dataclass
class EncodedImage:
    """Source data and diagnostics. Block indices are zero-based raster indices."""
    original_rgb: np.ndarray
    channels: np.ndarray
    metadata: dict
    payload_bits: str
    frame_bytes: bytes
    codebook: dict

    @property
    def level_shifted_channels(self):
        return self.channels - 128

    def _block_arrays(self, component, row, column):
        """Raw pixels, level-shifted block, table, transform and quantized values.

        A block's transform depends only on its own pixels, never on the blocks
        around it, so this can be reached from any block without walking the
        ones before it.
        """
        height, width = self.channels.shape[:2]
        if not (0 <= component < 3 and 0 <= row < (height+7)//8 and 0 <= column < (width+7)//8):
            raise ValueError("Block coordinates outside image.")
        plane = self.channels[row*8:row*8+8, column*8:column*8+8, component]
        raw = np.pad(plane, ((0, 8-plane.shape[0]), (0, 8-plane.shape[1])), mode="edge")
        block = raw - 128
        table = self._table(component)
        transformed = dct(block)
        return raw, block, table, transformed, quantize(transformed, table)

    def quantized_block(self, component, row, column):
        """Return the quantized coefficients of one block."""
        *_, quantized = self._block_arrays(component, row, column)
        return quantized

    def _table(self, component):
        return np.array(self.metadata["quantization_tables"][int(component != 0)])

    def previous_dc(self, component, row, column):
        """DC of the block before this one in transmission order, 0 for the first.

        The DC is read from that block's own quantized coefficients, so one step
        back is all this needs: a deep block costs the same as the first one.
        """
        columns = (self.channels.shape[1] + 7) // 8
        if column:
            return int(self.quantized_block(component, row, column - 1)[0, 0])
        if row:
            return int(self.quantized_block(component, row - 1, columns - 1)[0, 0])
        return 0

    def quantized_blocks(self, component):
        """Yield the quantised 8x8 blocks of one component in transmission order.

        The transform runs a strip of blocks at a time, so a whole image can be
        walked without holding every coefficient matrix in memory. The order is
        the order the payload uses: one row of blocks after another.
        """
        height, width = self.channels.shape[:2]
        table = self._table(component)
        for y in range(0, height, 8):
            strip = self.channels[y:y+8, :, component]
            strip = np.pad(strip, ((0, 8-len(strip)), (0, -width % 8)), mode="edge")
            blocks = strip.reshape(8, -1, 8).transpose(1, 0, 2)
            yield from quantize(dct(blocks - 128), table)

    def inspect_block(self, component, row, column) -> dict:
        """Return forward and inverse stages for one block on demand."""
        raw, block, table, transformed, q = self._block_arrays(component, row, column)
        dc = int(q[0, 0])
        previous = self.previous_dc(component, row, column)
        runs = list(_runs_from_values(_differential_values(q, previous)))
        restored = dequantize(q, table)
        return dict(raw=raw, shifted=block, dct=transformed, table=table, quantized=q,
                    zigzag=q[_Z], transmitted=tuple(_differential_values(q, previous)),
                    runs=runs, words=[self.codebook[r] for r in runs],
                    dequantized=restored, reconstructed=idct(restored) + 128,
                    dc=dc, previous_dc=previous, dc_difference=dc - previous,
                    bits="".join(self.codebook[r] for r in runs))

    def block_trace(self, component, row, column) -> BlockTrace:
        """Return the forward stages of one block as a typed trace."""
        stages = self.inspect_block(component, row, column)
        return BlockTrace(
            component=component, row=row, column=column,
            raw=stages["raw"], shifted=stages["shifted"], dct=stages["dct"],
            table=stages["table"], quantized=stages["quantized"],
            zigzag=tuple(int(value) for value in stages["zigzag"]),
            dc=stages["dc"], previous_dc=stages["previous_dc"],
            dc_difference=stages["dc_difference"],
            runs=tuple((int(count), int(value)) for count, value in stages["runs"]),
            words=tuple(stages["words"]), bits=stages["bits"],
        )

    @property
    def statistics(self):
        raw_bits = self.original_rgb.size * 8
        return dict(rgb_bits=raw_bits, payload_bits=len(self.payload_bits),
                    frame_bits=len(self.frame_bytes)*8, payload_ratio=raw_bits/len(self.payload_bits))


def _transmitted_runs(channels, tables):
    """Yield one block's run symbols at a time, in transmission order.

    A strip at a time is transformed to bound temporary storage, and each
    component keeps its own running DC, so the first symbol of every block
    carries the quantized DC difference instead of the absolute value.
    """
    height, width = channels.shape[:2]
    for component in range(3):
        table = tables[int(component != 0)]
        previous = 0
        for y in range(0, height, 8):
            strip = channels[y:y+8, :, component]
            strip = np.pad(strip, ((0, 8-len(strip)), (0, -width % 8)), mode="edge")
            blocks = strip.reshape(8, -1, 8).transpose(1, 0, 2)
            for block in quantize(dct(blocks - 128), table):
                yield tuple(_runs_from_values(_differential_values(block, previous)))
                previous = int(block[0, 0])


def encode_image(rgb, quality=50, *, max_image_pixels=DEFAULT_MAX_IMAGE_PIXELS,
                 max_frame_bytes=DEFAULT_MAX_FRAME_BYTES):
    """Encode an RGB array, retaining selected-block diagnostics on demand."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
        raise ValueError("Expected a nonempty height x width x 3 uint8 RGB array.")
    height, width = rgb.shape[:2]
    if type(max_image_pixels) is not int or height * width > max_image_pixels:
        raise ValueError("Image exceeds pixel limit or limit is invalid.")
    if type(max_frame_bytes) is not int or max_frame_bytes < 1:
        raise ValueError("Frame limit must be a positive integer.")
    tables = quantization_tables(quality)
    rgb = rgb.copy()
    channels = rgb_to_ycbcr(rgb)
    frequencies = Counter()
    for runs in _transmitted_runs(channels, tables):
        frequencies.update(runs)
    codebook = build_huffman_codebook(frequencies)
    if sum(n * len(codebook[r]) for r, n in frequencies.items()) > max_frame_bytes * 8:
        raise ValueError("Image payload exceeds frame byte limit.")
    # Repeat the transform to avoid retaining all run tuples or coefficient blocks.
    bits = "".join("".join(codebook[r] for r in runs)
                   for runs in _transmitted_runs(channels, tables))
    metadata = dict(height=height, width=width, quantization_tables=tables.tolist(),
                    codebook=[[list(r), codebook[r]] for r in sorted(codebook)])
    frame = serialize_frame(CodecID.IMAGE, metadata, bits, max_frame_bytes=max_frame_bytes,
                            max_image_pixels=max_image_pixels)
    return EncodedImage(rgb, channels, metadata, bits, frame, codebook)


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
    max_runs = block_count * 64
    entries = metadata["codebook"]
    if len(frame.payload_bits) > max_runs * max(len(word) for _, word in entries):
        raise ImageDecodeError("Image payload exceeds the maximum run count for its dimensions.")
    codebook = {tuple(pair): word for pair, word in entries}
    symbols = iter_decode_prefix(frame.payload_bits, codebook, max_decoded_symbols=max_runs)
    channels = np.empty((height, width, 3))
    first = []
    for component in range(3):
        table = tables[int(component != 0)]
        previous = 0
        for y in range(0, height, 8):
            for x in range(0, width, 8):
                q = _read_block(symbols)
                previous = _restore_dc(q, previous)
                if x == y == 0:
                    first.append(q)
                region = channels[y:y+8, x:x+8, component]
                region[:] = (idct(dequantize(q, table)) + 128)[:region.shape[0], :region.shape[1]]
    if next(symbols, None) is not None:
        raise ImageDecodeError("Trailing runs after final image block.")
    return DecodedImage(ycbcr_to_rgb(channels), tuple(first))


def _read_block_with_pairs(symbols):
    """Expand one block's runs and also return the symbols that made it."""
    values = []
    pairs = []
    while len(values) < 64:
        pair = next(symbols, None)
        if pair is None:
            raise ImageDecodeError("Truncated image block.")
        count, value = pair
        if len(values) + count > 64:
            raise ImageDecodeError("Run exceeds image block boundary.")
        if values and values[-1] == value:
            raise ImageDecodeError("Adjacent equal runs in an image block.")
        values.extend([value] * count)
        pairs.append((count, value))
    block = np.empty((8, 8), dtype=np.int16)
    block[_Z] = values
    return tuple(pairs), block


def decode_grid_trace(payload_bits: str, metadata: dict, row: int, column: int,
                      *, max_image_pixels=DEFAULT_MAX_IMAGE_PIXELS,
                      max_frame_bytes=DEFAULT_MAX_FRAME_BYTES) -> DecodedGridTrace:
    """Replay the decoder on a received payload, keeping every stage for one block.

    The payload is walked in transmission order because a block's position in
    the stream is what tells the decoder which block it is reading.
    """
    if not isinstance(payload_bits, str) or set(payload_bits) - {"0", "1"}:
        raise ImageDecodeError("Payload must be a binary string.")
    height, width = metadata["height"], metadata["width"]
    if type(max_image_pixels) is not int or height * width > max_image_pixels:
        raise ImageDecodeError("Image exceeds the pixel limit.")
    block_rows, block_columns = (height + 7) // 8, (width + 7) // 8
    if not (0 <= row < block_rows and 0 <= column < block_columns):
        raise ImageDecodeError("Block coordinates outside image.")
    tables = np.array(metadata["quantization_tables"])
    entries = metadata["codebook"]
    codebook = {tuple(pair): word for pair, word in entries}
    max_runs = 3 * block_rows * block_columns * 64
    if len(payload_bits) > max_runs * max(len(word) for _, word in entries):
        raise ImageDecodeError("Image payload exceeds the maximum run count for its dimensions.")

    symbols = iter_decode_prefix(payload_bits, codebook, max_decoded_symbols=max_runs)
    previous = [0, 0, 0]
    traces: list[DecodedBlockTrace | None] = [None, None, None]
    decoded = damaged = 0
    note = None
    for component in range(3):
        table = tables[int(component != 0)]
        for y in range(0, height, 8):
            for x in range(0, width, 8):
                try:
                    pairs, q = _read_block_with_pairs(symbols)
                except (ImageDecodeError, PrefixDecodeError):
                    damaged = 1
                    note = (f"The payload carries errors the channel code did not remove, so the "
                            f"run code stops at block {decoded + 1} of "
                            f"{3 * block_rows * block_columns}. Every block after that point is "
                            f"never read, and the picture keeps the damage.")
                    break
                decoded += 1
                dc_difference = int(q[0, 0])
                dc = dc_difference + previous[component]
                q[0, 0] = np.int16(dc)
                if y // 8 == row and x // 8 == column:
                    restored = dequantize(q, table)
                    traces[component] = DecodedBlockTrace(
                        component=component, row=row, column=column, pairs=pairs,
                        zigzag=tuple(int(value) for value in q[_Z]),
                        dc_difference=dc_difference,
                        previous_dc=previous[component], dc=dc, quantized=q,
                        dequantized=restored, inverse_dct=idct(restored),
                        level_shifted=idct(restored) + 128,
                    )
                previous[component] = dc
            if damaged:
                break
        if damaged:
            break

    found = [trace for trace in traces if trace is not None]
    if len(found) < 3:
        raise ImageDecodeError("The received payload did not reach all three components of this block.")
    rgb = ycbcr_to_rgb(np.stack([trace.level_shifted for trace in found], axis=-1))
    return DecodedGridTrace(row=row, column=column, blocks=tuple(found), rgb=rgb,
                            decoded_blocks=decoded, damaged_blocks=damaged, note=note)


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
    codebook = {tuple(pair): word for pair, word in metadata["codebook"]}
    channels = np.full((height, width, 3), 128.0)
    first = []
    damaged = 0
    symbols = iter_decode_prefix(frame.payload_bits, codebook, max_decoded_symbols=block_count * 64)
    for component in range(3):
        table = tables[int(component != 0)]
        previous = 0
        for y in range(0, height, 8):
            for x in range(0, width, 8):
                try:
                    q = _read_block(symbols)
                except (ImageDecodeError, PrefixDecodeError):
                    # Keep going: a broken run costs one block, not the whole picture.
                    damaged += 1
                    continue
                previous = _restore_dc(q, previous)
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

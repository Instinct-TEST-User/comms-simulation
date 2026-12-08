"""Even-parity Hamming (7,4) and extended Hamming (8,4) for MSB-first bit strings.

(7,4) positions are one-based in transmission order: p1, p2, d1, p4, d2, d3, d4.
(8,4) appends an overall even-parity bit as position 8, which turns every
double error into a detected but uncorrectable block instead of a silent
miscorrection.

A nonzero syndrome causes an attempted flip. In (7,4) multiple errors can
cause a wrong flip or a zero syndrome, so these diagnostics do not establish
success. In (8,4) a nonzero syndrome with a failing overall parity check is a
single error, and a nonzero syndrome with a passing check is a detected double
error that is left uncorrected.
"""

from dataclasses import dataclass
from io import StringIO

MODE_7_4 = "7,4"
MODE_8_4 = "8,4"
_WIDTH = {MODE_7_4: 7, MODE_8_4: 8}


class HammingInputError(ValueError):
    """A Hamming bitstream or its declared length is invalid."""


def _width(mode: str) -> int:
    try:
        return _WIDTH[mode]
    except KeyError:
        raise HammingInputError("Coding mode must be '7,4' or '8,4'.") from None


@dataclass(frozen=True, slots=True)
class HammingEncoding:
    """Encoded stream and the source length needed to strip padding."""

    encoded_bits: str
    original_bit_length: int

    @property
    def padding_count(self) -> int:
        """Number of zeros added to the right of the last data block."""
        return -self.original_bit_length % 4


@dataclass(frozen=True, slots=True)
class BlockDiagnostic:
    """Received block, syndrome, codeword after any attempted flip, and data."""

    received_block: str
    syndrome: int
    corrected_codeword: str
    data_bits: str
    parity_bit_error: bool = False
    detected_uncorrectable: bool = False

    @property
    def error_indicated(self) -> bool:
        """Whether the received parity checks indicate an error."""
        return self.syndrome != 0 or self.parity_bit_error or self.detected_uncorrectable

    @property
    def corrected_bit_position(self) -> int | None:
        """One-based position flipped by the decoder, if any."""
        if self.detected_uncorrectable:
            return None
        if self.parity_bit_error:
            return len(self.received_block)
        return self.syndrome or None


@dataclass(frozen=True, slots=True)
class HammingDecoding:
    """Recovered bits, retained block diagnostics, and the indication counts."""

    data_bits: str
    blocks: tuple[BlockDiagnostic, ...]
    indicated_block_count: int
    detected_uncorrectable_blocks: int = 0


def _validate_bits(bits: str) -> None:
    if not isinstance(bits, str) or set(bits) - {"0", "1"}:
        raise HammingInputError("Bits must be a string containing only 0 and 1.")


def _encode_block(data_bits: str) -> str:
    d1, d2, d3, d4 = map(int, data_bits)
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p4 = d2 ^ d3 ^ d4
    return f"{p1}{p2}{d1}{p4}{d2}{d3}{d4}"


def _encode_block_extended(data_bits: str) -> str:
    codeword = _encode_block(data_bits)
    return codeword + str(sum(map(int, codeword)) % 2)


def encode_block(data_bits: str, *, mode: str = MODE_7_4) -> str:
    """Encode exactly four data bits into one seven- or eight-bit codeword."""
    _validate_bits(data_bits)
    if len(data_bits) != 4:
        raise HammingInputError("A data block must contain exactly 4 bits.")
    return _encode_block(data_bits) if _width(mode) == 7 else _encode_block_extended(data_bits)


def _syndrome(received_block: str) -> int:
    p1, p2, d1, p4, d2, d3, d4 = map(int, received_block[:7])
    s1 = p1 ^ d1 ^ d2 ^ d4
    s2 = p2 ^ d1 ^ d3 ^ d4
    s4 = p4 ^ d2 ^ d3 ^ d4
    return s1 + 2 * s2 + 4 * s4


def _overall_parity_error(received_block: str) -> bool:
    """Whether the eight received bits have odd weight."""
    return sum(map(int, received_block)) % 2 == 1


def _data_bits(codeword: str) -> str:
    return codeword[2] + codeword[4] + codeword[5] + codeword[6]


def _validate_received_block(received_block: str) -> None:
    _validate_bits(received_block)
    if len(received_block) not in (7, 8):
        raise HammingInputError("A received block must contain exactly 7 or 8 bits.")


def calculate_syndrome(received_block: str) -> int:
    """Return zero or the one-based position indicated by the parity checks."""
    _validate_received_block(received_block)
    return _syndrome(received_block)


def _flip(received_block: str, index: int) -> str:
    flipped = "1" if received_block[index] == "0" else "0"
    return received_block[:index] + flipped + received_block[index + 1:]


def _decode_block(received_block: str) -> BlockDiagnostic:
    syndrome = _syndrome(received_block)
    if not syndrome:
        return BlockDiagnostic(received_block, 0, received_block, _data_bits(received_block))
    codeword = _flip(received_block, syndrome - 1)
    return BlockDiagnostic(received_block, syndrome, codeword, _data_bits(codeword))


def _decode_block_extended(received_block: str) -> BlockDiagnostic:
    syndrome = _syndrome(received_block)
    parity_error = _overall_parity_error(received_block)
    if not syndrome and not parity_error:
        return BlockDiagnostic(received_block, 0, received_block, _data_bits(received_block))
    if not syndrome:
        # The seven-bit word is a valid codeword, so the overall parity bit itself is wrong.
        codeword = _flip(received_block, 7)
        return BlockDiagnostic(received_block, 0, codeword, _data_bits(received_block),
                               parity_bit_error=True)
    if not parity_error:
        # Two errors: detected, and deliberately left uncorrected.
        return BlockDiagnostic(received_block, syndrome, received_block,
                               _data_bits(received_block), detected_uncorrectable=True)
    codeword = _flip(received_block, syndrome - 1)
    return BlockDiagnostic(received_block, syndrome, codeword, _data_bits(codeword))


def decode_block(received_block: str) -> BlockDiagnostic:
    """Decode one seven- or eight-bit block and report the attempted correction."""
    _validate_received_block(received_block)
    return _decode_block(received_block) if len(received_block) == 7 else _decode_block_extended(received_block)


def encode_bits(data_bits: str, *, mode: str = MODE_7_4) -> HammingEncoding:
    """Encode a stream, adding zero to three right-padding bits as needed."""
    _validate_bits(data_bits)
    encode = _encode_block if _width(mode) == 7 else _encode_block_extended
    encoded = StringIO()
    for start in range(0, len(data_bits), 4):
        encoded.write(encode(data_bits[start:start + 4].ljust(4, "0")))
    return HammingEncoding(encoded.getvalue(), len(data_bits))


def decode_bits_without_correction(
    received_bits: str, original_bit_length: int, *, mode: str = MODE_7_4,
) -> str:
    """Read the data positions of each received codeword without any correction.

    This is the assignment's direct-decoding path: the receiver reads the same
    received bits as the correcting decoder, but ignores every syndrome, so an
    error in a data position stays in the output and an error in a parity
    position is silently dropped.
    """
    _validate_bits(received_bits)
    width = _width(mode)
    if type(original_bit_length) is not int or original_bit_length < 0:
        raise HammingInputError("Original bit length must be a nonnegative integer.")
    if len(received_bits) % width:
        raise HammingInputError(f"Received bits must contain whole {width}-bit blocks.")
    if len(received_bits) // width != (original_bit_length + 3) // 4:
        raise HammingInputError("Received block count does not match the original bit length.")

    # Offsets 2, 4, 5, 6 of every block are d1..d4; interleave them block by block.
    data = "".join(map("".join, zip(
        received_bits[2::width], received_bits[4::width],
        received_bits[5::width], received_bits[6::width])))
    return data[:original_bit_length]


def decode_bits(
    received_bits: str,
    original_bit_length: int,
    *,
    mode: str = MODE_7_4,
    max_diagnostic_blocks: int | None = None,
) -> HammingDecoding:
    """Decode whole codewords and trim only the padding implied by the source length.

    Block diagnostics keep all four decoded data bits, including any padding.
    By default keep all diagnostics. Supply a limit to retain only the first
    blocks while still decoding and counting indications for the entire stream.
    """
    _validate_bits(received_bits)
    width = _width(mode)
    if type(original_bit_length) is not int or original_bit_length < 0:
        raise HammingInputError("Original bit length must be a nonnegative integer.")
    if max_diagnostic_blocks is not None and (
        type(max_diagnostic_blocks) is not int or max_diagnostic_blocks < 0
    ):
        raise ValueError("Diagnostic block limit must be a nonnegative integer.")
    if len(received_bits) % width:
        raise HammingInputError(f"Received bits must contain whole {width}-bit blocks.")
    expected_blocks = (original_bit_length + 3) // 4
    if len(received_bits) // width != expected_blocks:
        raise HammingInputError("Received block count does not match the original bit length.")

    decode = _decode_block if width == 7 else _decode_block_extended
    decoded = StringIO()
    diagnostics = []
    indicated_blocks = 0
    uncorrectable_blocks = 0
    for block_index in range(expected_blocks):
        start = width * block_index
        block = decode(received_bits[start:start + width])
        remaining_bits = original_bit_length - 4 * block_index
        decoded.write(block.data_bits[:remaining_bits])
        indicated_blocks += block.error_indicated
        uncorrectable_blocks += block.detected_uncorrectable
        if max_diagnostic_blocks is None or block_index < max_diagnostic_blocks:
            diagnostics.append(block)
    return HammingDecoding(decoded.getvalue(), tuple(diagnostics), indicated_blocks, uncorrectable_blocks)

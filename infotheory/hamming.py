"""Even-parity Hamming (7,4) for MSB-first bit strings.

Positions are one-based in transmission order: p1, p2, d1, p4, d2, d3, d4.
A nonzero syndrome causes an attempted flip. Multiple errors can cause a
wrong flip or a zero syndrome, so these diagnostics do not establish success.
"""

from dataclasses import dataclass
from io import StringIO


class HammingInputError(ValueError):
    """A Hamming bitstream or its declared length is invalid."""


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

    @property
    def error_indicated(self) -> bool:
        """Whether the received parity checks indicate an error."""
        return self.syndrome != 0

    @property
    def corrected_bit_position(self) -> int | None:
        """One-based position flipped by the decoder, if any."""
        return self.syndrome or None


@dataclass(frozen=True, slots=True)
class HammingDecoding:
    """Recovered bits, retained block diagnostics, and total nonzero syndromes."""

    data_bits: str
    blocks: tuple[BlockDiagnostic, ...]
    indicated_block_count: int


def _validate_bits(bits: str) -> None:
    if not isinstance(bits, str) or set(bits) - {"0", "1"}:
        raise HammingInputError("Bits must be a string containing only 0 and 1.")


def _encode_block(data_bits: str) -> str:
    d1, d2, d3, d4 = map(int, data_bits)
    p1 = d1 ^ d2 ^ d4
    p2 = d1 ^ d3 ^ d4
    p4 = d2 ^ d3 ^ d4
    return f"{p1}{p2}{d1}{p4}{d2}{d3}{d4}"


def encode_block(data_bits: str) -> str:
    """Encode exactly four data bits into one seven-bit codeword."""
    _validate_bits(data_bits)
    if len(data_bits) != 4:
        raise HammingInputError("A data block must contain exactly 4 bits.")
    return _encode_block(data_bits)


def _syndrome(received_block: str) -> int:
    p1, p2, d1, p4, d2, d3, d4 = map(int, received_block)
    s1 = p1 ^ d1 ^ d2 ^ d4
    s2 = p2 ^ d1 ^ d3 ^ d4
    s4 = p4 ^ d2 ^ d3 ^ d4
    return s1 + 2 * s2 + 4 * s4


def _validate_received_block(received_block: str) -> None:
    _validate_bits(received_block)
    if len(received_block) != 7:
        raise HammingInputError("A received block must contain exactly 7 bits.")


def calculate_syndrome(received_block: str) -> int:
    """Return zero or the one-based position indicated by the parity checks."""
    _validate_received_block(received_block)
    return _syndrome(received_block)


def _decode_block(received_block: str) -> BlockDiagnostic:
    syndrome = _syndrome(received_block)
    codeword = received_block
    if syndrome:
        index = syndrome - 1
        flipped = "1" if received_block[index] == "0" else "0"
        codeword = received_block[:index] + flipped + received_block[index + 1:]
    return BlockDiagnostic(received_block, syndrome, codeword, codeword[2] + codeword[4:])


def decode_block(received_block: str) -> BlockDiagnostic:
    """Decode one seven-bit block and report the attempted correction."""
    _validate_received_block(received_block)
    return _decode_block(received_block)


def encode_bits(data_bits: str) -> HammingEncoding:
    """Encode a stream, adding zero to three right-padding bits as needed."""
    _validate_bits(data_bits)
    encoded = StringIO()
    for start in range(0, len(data_bits), 4):
        encoded.write(_encode_block(data_bits[start:start + 4].ljust(4, "0")))
    return HammingEncoding(encoded.getvalue(), len(data_bits))


def decode_bits_without_correction(received_bits: str, original_bit_length: int) -> str:
    """Read the data positions of each received codeword without any correction.

    This is the assignment's direct-decoding path: the receiver reads the same
    received bits as the correcting decoder, but ignores every syndrome, so an
    error in a data position stays in the output and an error in a parity
    position is silently dropped.
    """
    _validate_bits(received_bits)
    if type(original_bit_length) is not int or original_bit_length < 0:
        raise HammingInputError("Original bit length must be a nonnegative integer.")
    if len(received_bits) % 7:
        raise HammingInputError("Received bits must contain whole 7-bit blocks.")
    if len(received_bits) // 7 != (original_bit_length + 3) // 4:
        raise HammingInputError("Received block count does not match the original bit length.")

    # Offsets 2, 4, 5, 6 of every block are d1..d4; interleave them block by block.
    data = "".join(map("".join, zip(
        received_bits[2::7], received_bits[4::7], received_bits[5::7], received_bits[6::7])))
    return data[:original_bit_length]

def decode_bits(
    received_bits: str,
    original_bit_length: int,
    *,
    max_diagnostic_blocks: int | None = None,
) -> HammingDecoding:
    """Decode whole codewords and trim only the padding implied by the source length.

    Block diagnostics keep all four decoded data bits, including any padding.
    By default keep all diagnostics. Supply a limit to retain only the first
    blocks while still decoding and counting indications for the entire stream.
    """
    _validate_bits(received_bits)
    if type(original_bit_length) is not int or original_bit_length < 0:
        raise HammingInputError("Original bit length must be a nonnegative integer.")
    if max_diagnostic_blocks is not None and (
        type(max_diagnostic_blocks) is not int or max_diagnostic_blocks < 0
    ):
        raise ValueError("Diagnostic block limit must be a nonnegative integer.")
    if len(received_bits) % 7:
        raise HammingInputError("Received bits must contain whole 7-bit blocks.")
    expected_blocks = (original_bit_length + 3) // 4
    if len(received_bits) // 7 != expected_blocks:
        raise HammingInputError("Received block count does not match the original bit length.")

    decoded = StringIO()
    diagnostics = []
    indicated_blocks = 0
    for block_index in range(expected_blocks):
        start = 7 * block_index
        block = _decode_block(received_bits[start:start + 7])
        remaining_bits = original_bit_length - 4 * block_index
        decoded.write(block.data_bits[:remaining_bits])
        indicated_blocks += block.error_indicated
        if max_diagnostic_blocks is None or block_index < max_diagnostic_blocks:
            diagnostics.append(block)
    return HammingDecoding(decoded.getvalue(), tuple(diagnostics), indicated_blocks)

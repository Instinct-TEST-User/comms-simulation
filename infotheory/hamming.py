"""Even-parity Hamming (7,4) for MSB-first bit strings.

Positions are one-based in transmission order: p1, p2, d1, p4, d2, d3, d4.
A nonzero syndrome causes an attempted flip. Multiple errors can cause a
wrong flip or a zero syndrome, so these diagnostics do not establish success.

The extended code adds one overall parity bit to the seven-bit word. The
lectures cover only (7,4); the (8,4) code below follows the standard definition,
in which two errors change the circles' syndrome but leave the total parity
even, so the receiver can tell "one error, corrected" from "two errors,
detected and left alone".

The course (lecture 9) draws the code as three overlapping circles, one per
parity check. ``CIRCLE_POSITIONS`` holds the seven transmitted positions that
belong to each circle, and ``REGIONS`` maps every region of that drawing to the
position that sits in it, so the dashboard can show the same picture.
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
    detected_uncorrectable: bool = False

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
    detected_uncorrectable_blocks: int = 0


CIRCLES: tuple[str, ...] = ("red", "green", "blue")

# The three parity groups of the transmitted word, as circles of the drawing.
CIRCLE_POSITIONS: dict[str, tuple[int, int, int, int]] = {
    "red": (1, 3, 5, 7),
    "green": (2, 3, 6, 7),
    "blue": (4, 5, 6, 7),
}


@dataclass(frozen=True, slots=True)
class Region:
    """One region of the three-circle drawing and the bit that sits in it."""

    key: str
    circles: tuple[str, ...]
    position: int
    label: str
    role: str

    @property
    def is_parity(self) -> bool:
        """Whether the bit in this region is a parity bit added by the encoder."""
        return self.role == "parity"


# Ordered by transmitted position, which is also the order the bits are sent.
REGIONS: tuple[Region, ...] = (
    Region("red", ("red",), 1, "p1", "parity"),
    Region("green", ("green",), 2, "p2", "parity"),
    Region("red-green", ("red", "green"), 3, "d1", "data"),
    Region("blue", ("blue",), 4, "p4", "parity"),
    Region("red-blue", ("red", "blue"), 5, "d2", "data"),
    Region("green-blue", ("green", "blue"), 6, "d3", "data"),
    Region("red-green-blue", ("red", "green", "blue"), 7, "d4", "data"),
)
REGION_BY_KEY: dict[str, Region] = {region.key: region for region in REGIONS}
REGION_BY_POSITION: dict[int, Region] = {region.position: region for region in REGIONS}
_REGION_BY_CIRCLES: dict[frozenset[str], Region] = {
    frozenset(region.circles): region for region in REGIONS
}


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


def circle_parity(codeword: str, circle: str) -> int:
    """Return the parity (0 even, 1 odd) of the bits inside one circle."""
    _validate_received_block(codeword)
    if circle not in CIRCLE_POSITIONS:
        raise ValueError(f"Unknown circle: {circle!r}.")
    total = 0
    for position in CIRCLE_POSITIONS[circle]:
        total ^= int(codeword[position - 1])
    return total


def block_regions(codeword: str) -> dict[str, int]:
    """Return the bit in every region of the three-circle drawing."""
    _validate_received_block(codeword)
    return {region.key: int(codeword[region.position - 1]) for region in REGIONS}


@dataclass(frozen=True, slots=True)
class BlockLayout:
    """A seven-bit word placed in the three circles, as lecture 9 draws it."""

    codeword: str
    values: dict[str, int]
    parities: dict[str, int]

    @property
    def odd_circles(self) -> tuple[str, ...]:
        """Circles whose bits do not have even parity, in drawing order."""
        return tuple(circle for circle in CIRCLES if self.parities[circle])

    @property
    def flagged_region(self) -> Region | None:
        """The region the odd circles point at, or None when all three are even."""
        odd = self.odd_circles
        if not odd:
            return None
        return _REGION_BY_CIRCLES[frozenset(odd)]

    @property
    def parity_bits(self) -> dict[str, int]:
        """The parity bit the encoder added for each circle."""
        return {circle: self.values[REGION_BY_POSITION[CIRCLE_POSITIONS[circle][0]].key]
                for circle in CIRCLES}


def block_layout(codeword: str) -> BlockLayout:
    """Place a seven-bit word in the three circles and report each circle's parity."""
    _validate_received_block(codeword)
    return BlockLayout(codeword, block_regions(codeword),
                       {circle: circle_parity(codeword, circle) for circle in CIRCLES})


def locate_region(received_block: str) -> Region | None:
    """Return the single region the odd circles point at, or None when none is odd."""
    return block_layout(received_block).flagged_region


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


MODE_7_4 = "7,4"
MODE_8_4 = "8,4"
MODES: tuple[str, str] = (MODE_7_4, MODE_8_4)
DEFAULT_MODE = MODE_7_4


def block_width(mode: str = DEFAULT_MODE) -> int:
    """Transmitted bits per four data bits for one coding mode."""
    if mode == MODE_7_4:
        return 7
    if mode == MODE_8_4:
        return 8
    raise HammingInputError("Coding mode must be '7,4' or '8,4'.")


def encode_bits(data_bits: str, mode: str = DEFAULT_MODE) -> HammingEncoding:
    """Encode a stream, adding zero to three right-padding bits as needed."""
    _validate_bits(data_bits)
    encode = _encode_block if block_width(mode) == 7 else encode_block_extended
    encoded = StringIO()
    for start in range(0, len(data_bits), 4):
        encoded.write(encode(data_bits[start:start + 4].ljust(4, "0")))
    return HammingEncoding(encoded.getvalue(), len(data_bits))


def decode_bits_without_correction(received_bits: str, original_bit_length: int,
                                   mode: str = DEFAULT_MODE) -> str:
    """Read the data positions of each received codeword without any correction.

    This is the assignment's direct-decoding path: the receiver reads the same
    received bits as the correcting decoder, but ignores every syndrome, so an
    error in a data position stays in the output and an error in a parity
    position is silently dropped.
    """
    _validate_bits(received_bits)
    if type(original_bit_length) is not int or original_bit_length < 0:
        raise HammingInputError("Original bit length must be a nonnegative integer.")
    width = block_width(mode)
    if len(received_bits) % width:
        raise HammingInputError(f"Received bits must contain whole {width}-bit blocks.")
    if len(received_bits) // width != (original_bit_length + 3) // 4:
        raise HammingInputError("Received block count does not match the original bit length.")

    # Offsets 2, 4, 5, 6 of every block are d1..d4; interleave them block by block.
    data = "".join(map("".join, zip(
        received_bits[2::width], received_bits[4::width], received_bits[5::width],
        received_bits[6::width])))
    return data[:original_bit_length]

def decode_bits(
    received_bits: str,
    original_bit_length: int,
    mode: str = DEFAULT_MODE,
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
    width = block_width(mode)
    if len(received_bits) % width:
        raise HammingInputError(f"Received bits must contain whole {width}-bit blocks.")
    expected_blocks = (original_bit_length + 3) // 4
    if len(received_bits) // width != expected_blocks:
        raise HammingInputError("Received block count does not match the original bit length.")

    decode = _decode_block if width == 7 else _decode_block_extended_as_block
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
    return HammingDecoding(decoded.getvalue(), tuple(diagnostics), indicated_blocks,
                           uncorrectable_blocks)


# --------------------------------------------------------------------------- #
# extended (8,4) code: one overall parity bit makes two errors detectable
# --------------------------------------------------------------------------- #
OVERALL_PARITY_POSITION = 8

VERDICTS: dict[str, str] = {
    "none": "no error",
    "single": "one error, corrected",
    "parity": "the overall parity bit is wrong, corrected",
    "double": "two errors detected, not corrected",
}


def flip_bits(word: str, positions) -> str:
    """Return the word with the given one-based positions flipped."""
    _validate_bits(word)
    flipped = list(word)
    for position in positions:
        if not 1 <= position <= len(word):
            raise ValueError(f"Position {position} is outside a {len(word)}-bit word.")
        index = position - 1
        flipped[index] = "1" if flipped[index] == "0" else "0"
    return "".join(flipped)


@dataclass(frozen=True, slots=True)
class ExtendedBlockDiagnostic:
    """A received eight-bit word and what the extended receiver concludes."""

    received_block: str
    syndrome: int
    overall_parity: int
    verdict: str
    corrected_codeword: str
    data_bits: str

    @property
    def corrected_position(self) -> int | None:
        """One-based position the receiver flipped, if it flipped one."""
        if self.verdict == "single":
            return self.syndrome
        if self.verdict == "parity":
            return OVERALL_PARITY_POSITION
        return None

    @property
    def corrected(self) -> bool:
        """Whether the receiver changed the word."""
        return self.corrected_position is not None

    @property
    def error_detected(self) -> bool:
        """Whether the receiver reports an error at all."""
        return self.verdict != "none"

    @property
    def verdict_text(self) -> str:
        """The conclusion, in the words the dashboard prints."""
        return VERDICTS[self.verdict]


def _decode_block_extended_as_block(received_block: str) -> BlockDiagnostic:
    """Decode one eight-bit block into the same record the seven-bit path uses."""
    diagnostic = decode_block_extended(received_block)
    return BlockDiagnostic(
        received_block=received_block,
        syndrome=diagnostic.syndrome,
        corrected_codeword=diagnostic.corrected_codeword,
        data_bits=diagnostic.data_bits,
        detected_uncorrectable=diagnostic.verdict == "double",
    )


def encode_block_extended(data_bits: str) -> str:
    """Encode four data bits into one eight-bit extended Hamming codeword.

    The first seven positions are the (7,4) word. Position eight is an overall
    parity bit chosen so the whole word holds an even number of ones.
    """
    word = encode_block(data_bits)
    return word + str(word.count("1") % 2)


def decode_block_extended(received_block: str) -> ExtendedBlockDiagnostic:
    """Decode one eight-bit block and say what the receiver concludes.

    The seven check bits give the usual syndrome. The overall parity bit says
    whether the word holds an odd number of ones, which is what separates one
    error from two: with one error the syndrome is nonzero and the total parity
    is odd, so the named bit is flipped; with two errors the syndrome is
    nonzero and the total parity is even, so the receiver reports the block and
    leaves it alone.
    """
    _validate_bits(received_block)
    if len(received_block) != 8:
        raise HammingInputError("A received extended block must contain exactly 8 bits.")
    seven, overall = received_block[:7], int(received_block[7])
    syndrome = _syndrome(seven)
    overall_parity = (seven.count("1") + overall) % 2

    if syndrome == 0 and overall_parity == 0:
        verdict = "none"
    elif syndrome == 0:
        verdict = "parity"
    elif overall_parity:
        verdict = "single"
    else:
        verdict = "double"

    codeword = received_block
    if verdict == "single":
        index = syndrome - 1
        codeword = received_block[:index] + ("1" if received_block[index] == "0" else "0") \
            + received_block[index + 1:]
    elif verdict == "parity":
        index = OVERALL_PARITY_POSITION - 1
        codeword = received_block[:index] + ("1" if received_block[index] == "0" else "0") \
            + received_block[index + 1:]
    return ExtendedBlockDiagnostic(received_block, syndrome, overall_parity, verdict,
                                   codeword, codeword[2] + codeword[4:7])

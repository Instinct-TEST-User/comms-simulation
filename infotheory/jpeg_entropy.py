"""JPEG baseline entropy coding: AC run-length coding and Huffman coding.

This module is the standard JPEG baseline scheme, not the run-pair codec the
dashboard's image payload uses. It takes quantised coefficients in zigzag order
and turns them into the bit stream a baseline JPEG encoder produces:

* the DC coefficient is coded on its own, as the difference against the DC of
  the previous block of the same component;
* the 63 AC coefficients are coded as RUN/SIZE symbols: how many zeros come
  before the next nonzero coefficient, and how many bits that coefficient
  needs. EOB ends the block, ZRL is one symbol for sixteen zeros;
* every symbol is written with the standard luminance or chrominance Huffman
  table, followed by the coefficient's amplitude bits.

The tables are the ones printed in ITU-T T.81 Annex K.3 and used by every
baseline JPEG file, so the codes here match the codes in a real .jpg stream.

Nothing in this module decides a number: it is given the coefficients the
image codec actually produced, and every table and code it prints is the one
it used to build the bit stream.
"""

from __future__ import annotations

from dataclasses import dataclass

from .image_codec import ImageDecodeError


class EntropyCodingError(ValueError):
    """A coefficient block or a bit stream cannot be coded or decoded."""


# --------------------------------------------------------------------------- #
# the standard tables (ITU-T T.81, Annex K.3)
# --------------------------------------------------------------------------- #
# BITS[i] counts the codes that are i+1 bits long; HUFFVAL lists the symbols in
# code order. Canonical code assignment (T.81 C.2) turns the two into codes.
DC_LUMINANCE_BITS = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
DC_LUMINANCE_VALUES = tuple(range(12))

DC_CHROMINANCE_BITS = (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
DC_CHROMINANCE_VALUES = tuple(range(12))

AC_LUMINANCE_BITS = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D)
AC_LUMINANCE_VALUES = (
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
    0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
    0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
    0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
)

AC_CHROMINANCE_BITS = (0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77)
AC_CHROMINANCE_VALUES = (
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
    0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
    0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
    0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
)

EOB = 0x00
ZRL = 0xF0
MAX_RUN = 15


@dataclass(frozen=True, slots=True)
class HuffmanTable:
    """One standard table: its length counts, its symbols, and the codes it gives them."""

    name: str
    short_name: str
    bits: tuple[int, ...]
    values: tuple[int, ...]
    codes: dict[int, str]

    def code(self, symbol: int) -> str:
        """The codeword for one symbol, or raise when the table has no such symbol."""
        try:
            return self.codes[symbol]
        except KeyError:
            raise EntropyCodingError(
                f"{self.name} has no code for symbol 0x{symbol:02X}.") from None

    def rows(self) -> tuple[tuple[int, str, int], ...]:
        """(symbol, codeword, bit length) for every symbol, in code order."""
        return tuple((symbol, self.codes[symbol], len(self.codes[symbol])) for symbol in self.values)

    @property
    def counts(self) -> tuple[int, ...]:
        """How many codes there are of each length, indexed from one bit."""
        lengths = [0] * 17
        for word in self.codes.values():
            lengths[len(word)] += 1
        return tuple(lengths)


def _canonical_codes(bits: tuple[int, ...], values: tuple[int, ...]) -> dict[int, str]:
    """Assign canonical codes exactly as T.81 Annex C does."""
    if len(bits) != 16:
        raise EntropyCodingError("A table needs sixteen length counts.")
    if sum(bits) != len(values):
        raise EntropyCodingError("The length counts and the symbol list disagree.")
    codes: dict[int, str] = {}
    code = 0
    position = 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            codes[values[position]] = format(code, f"0{length}b")
            position += 1
            code += 1
        code <<= 1
    if len(set(codes.values())) != len(codes):
        raise EntropyCodingError("The table does not assign a distinct code to every symbol.")
    return codes


def _table(name: str, short_name: str, bits, values) -> HuffmanTable:
    return HuffmanTable(name, short_name, tuple(bits), tuple(values),
                        _canonical_codes(tuple(bits), tuple(values)))


DC_LUMINANCE = _table("DC luminance", "DC Y", DC_LUMINANCE_BITS, DC_LUMINANCE_VALUES)
DC_CHROMINANCE = _table("DC chrominance", "DC C", DC_CHROMINANCE_BITS, DC_CHROMINANCE_VALUES)
AC_LUMINANCE = _table("AC luminance", "AC Y", AC_LUMINANCE_BITS, AC_LUMINANCE_VALUES)
AC_CHROMINANCE = _table("AC chrominance", "AC C", AC_CHROMINANCE_BITS, AC_CHROMINANCE_VALUES)

TABLES = (DC_LUMINANCE, AC_LUMINANCE, DC_CHROMINANCE, AC_CHROMINANCE)


def tables_for(component: int) -> tuple[HuffmanTable, HuffmanTable]:
    """The (DC, AC) pair a component uses: luminance for Y, chrominance for Cb and Cr."""
    if component not in (0, 1, 2):
        raise EntropyCodingError("A component is 0 (Y), 1 (Cb) or 2 (Cr).")
    return (DC_LUMINANCE, AC_LUMINANCE) if component == 0 else (DC_CHROMINANCE, AC_CHROMINANCE)


# --------------------------------------------------------------------------- #
# amplitude coding: SIZE, the amplitude bits, and the way back
# --------------------------------------------------------------------------- #
def magnitude_category(value: int) -> int:
    """SIZE: how many bits it takes to write the coefficient, zero for zero."""
    if type(value) is not int:
        raise EntropyCodingError("A coefficient must be an integer.")
    return abs(value).bit_length()


def amplitude_bits(value: int, size: int | None = None) -> str:
    """The extra bits that carry the coefficient itself.

    A positive value is written in plain binary. A negative value is written as
    the one's complement of its magnitude, which is what "the low SIZE bits of
    the value" means for a negative number and what a JPEG decoder inverts.
    """
    if type(value) is not int:
        raise EntropyCodingError("A coefficient must be an integer.")
    size = magnitude_category(value) if size is None else size
    if size == 0:
        if value:
            raise EntropyCodingError("Only zero has SIZE 0.")
        return ""
    if magnitude_category(value) != size:
        raise EntropyCodingError(f"{value} does not fit in SIZE {size}.")
    if value > 0:
        return format(value, f"0{size}b")
    return format(value + (1 << size) - 1, f"0{size}b")


def amplitude_value(bits: str) -> int:
    """Turn amplitude bits back into the signed coefficient."""
    if not bits or set(bits) - {"0", "1"}:
        raise EntropyCodingError("Amplitude bits must be a nonempty binary string.")
    size = len(bits)
    value = int(bits, 2)
    return value if value >= 1 << (size - 1) else value - (1 << size) + 1


def run_size_symbol(run: int, size: int) -> int:
    """The one-byte AC symbol: four bits of run, four bits of size."""
    if not 0 <= run <= MAX_RUN or not 0 <= size <= 10:
        raise EntropyCodingError("An AC symbol holds a run of 0 to 15 and a size of 0 to 10.")
    return (run << 4) | size


def symbol_text(symbol: int) -> str:
    """How the dashboard writes one AC symbol."""
    if symbol == EOB:
        return "EOB"
    if symbol == ZRL:
        return "ZRL"
    return f"({symbol >> 4}, {symbol & 0x0F})"


# --------------------------------------------------------------------------- #
# one block, both ways
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class AcEvent:
    """One AC coefficient as it is written: a RUN/SIZE symbol and its amplitude bits."""

    symbol: int
    run: int
    size: int
    coefficient: int | None
    amplitude: str
    code: str

    @property
    def kind(self) -> str:
        """run-size, eob or zrl."""
        return {EOB: "eob", ZRL: "zrl"}.get(self.symbol, "run-size")

    @property
    def label(self) -> str:
        """How the dashboard writes this event."""
        return symbol_text(self.symbol)


@dataclass(frozen=True, slots=True)
class BlockEntropy:
    """Everything the encoder did to one block."""

    component: int
    row: int
    column: int
    zigzag: tuple[int, ...]
    dc: int
    previous_dc: int
    dc_difference: int
    dc_size: int
    dc_amplitude: str
    dc_code: str
    events: tuple[AcEvent, ...]
    bits: str

    @property
    def dc_symbol(self) -> str:
        """The DC symbol as the dashboard writes it."""
        return f"({self.dc_size})"

    @property
    def symbol_count(self) -> int:
        """How many symbols this block needed, DC included."""
        return 1 + len(self.events)


@dataclass(frozen=True, slots=True)
class AcDecodeStep:
    """One AC symbol as the decoder read it, with the positions it filled."""

    number: int
    code: str
    symbol: int
    run: int
    size: int
    amplitude: str
    coefficient: int | None
    zeros: int
    explanation: str

    @property
    def label(self) -> str:
        """How the dashboard writes this symbol."""
        return symbol_text(self.symbol)


@dataclass(frozen=True, slots=True)
class BlockDecodeTrace:
    """The standard decoding of one block: the DC difference, then every AC symbol."""

    component: int
    dc_code: str
    dc_size: int
    dc_amplitude: str
    dc_difference: int
    previous_dc: int
    dc: int
    steps: tuple[AcDecodeStep, ...]
    zigzag: tuple[int, ...]
    bit_count: int

    @property
    def symbol_count(self) -> int:
        """How many symbols the block needed, DC included."""
        return 1 + len(self.steps)


def decode_block_trace(bits: str, *, component: int = 0,
                       previous_dc: int = 0) -> BlockDecodeTrace:
    """Decode one block the way a baseline JPEG decoder does, symbol by symbol.

    Huffman decoding yields the DC size and then the AC run/size symbols. The DC
    amplitude is a difference, added to the predictor for this component; each AC
    symbol is expanded into the coefficients it stands for, with ZRL filling 16
    zeros and EOB filling everything that is left.
    """
    reader = _Reader(bits, component=component)
    start = reader.position
    dc_size, dc_code = reader.dc_symbol()
    if dc_size:
        dc_amplitude = reader.take(dc_size)
        difference = amplitude_value(dc_amplitude)
    else:
        dc_amplitude, difference = "", 0
    coefficients = [previous_dc + difference]
    steps: list[AcDecodeStep] = []
    while len(coefficients) < 64:
        symbol, code = reader.ac_symbol_with_code()
        run, size = symbol >> 4, symbol & 0x0F
        if symbol == EOB:
            zeros = 64 - len(coefficients)
            steps.append(AcDecodeStep(len(steps) + 1, code, symbol, 0, 0, "", None, zeros,
                                      f"end of block: the last {zeros} positions are zero"))
            coefficients.extend([0] * zeros)
            break
        if size == 0:
            if run != MAX_RUN:
                raise EntropyCodingError("An AC symbol with size zero must be ZRL.")
            if len(coefficients) + 16 > 64:
                raise EntropyCodingError("A zero run crosses the end of the block.")
            steps.append(AcDecodeStep(len(steps) + 1, code, symbol, MAX_RUN, 0, "", None, 16,
                                      "16 zeros, none of them written out (ZRL)"))
            coefficients.extend([0] * 16)
            continue
        if len(coefficients) + run > 63:
            raise EntropyCodingError("A zero run crosses the end of the block.")
        amplitude = reader.take(size)
        value = amplitude_value(amplitude)
        coefficients.extend([0] * run)
        coefficients.append(value)
        steps.append(AcDecodeStep(
            len(steps) + 1, code, symbol, run, size, amplitude, value, run,
            "no zeros before it" if run == 0 else f"{run} zeros before it"))
    return BlockDecodeTrace(reader.component, dc_code, dc_size, dc_amplitude, difference,
                            previous_dc, coefficients[0], tuple(steps), tuple(coefficients),
                            reader.position - start)


@dataclass(frozen=True, slots=True)
class DecodedBlock:
    """What the decoder read back out of the bit stream for one block."""

    component: int
    row: int
    column: int
    dc_difference: int
    dc: int
    symbols: tuple[int, ...]
    zigzag: tuple[int, ...]
    bit_count: int


def _check_zigzag(values, component: int) -> tuple[int, ...]:
    if len(values) != 64:
        raise EntropyCodingError("A block holds 64 coefficients in zigzag order.")
    if any(type(value) is not int for value in values):
        raise EntropyCodingError("Coefficients must be integers.")
    if not 0 <= component <= 2:
        raise EntropyCodingError("A component is 0 (Y), 1 (Cb) or 2 (Cr).")
    return tuple(values)


def encode_block(values, *, component: int = 0, previous_dc: int = 0,
                 row: int = 0, column: int = 0) -> BlockEntropy:
    """Code one block of quantised coefficients in zigzag order."""
    zigzag = _check_zigzag(values, component)
    dc_table, ac_table = tables_for(component)
    dc = zigzag[0]
    difference = dc - previous_dc
    dc_size = magnitude_category(difference)
    if dc_size > 11:
        raise EntropyCodingError("A DC difference larger than 11 bits is outside baseline JPEG.")
    dc_amplitude = amplitude_bits(difference, dc_size)
    dc_code = dc_table.code(dc_size)

    pieces = [dc_code, dc_amplitude]
    events = []
    run = 0
    for coefficient in zigzag[1:]:
        if coefficient == 0:
            run += 1
            continue
        while run > MAX_RUN:
            symbol = ZRL
            code = ac_table.code(symbol)
            events.append(AcEvent(symbol, MAX_RUN, 0, None, "", code))
            pieces.append(code)
            run -= 16
        size = magnitude_category(coefficient)
        if size > 10:
            raise EntropyCodingError("An AC coefficient larger than 10 bits is outside baseline JPEG.")
        symbol = run_size_symbol(run, size)
        code = ac_table.code(symbol)
        amplitude = amplitude_bits(coefficient, size)
        events.append(AcEvent(symbol, run, size, coefficient, amplitude, code))
        pieces.extend((code, amplitude))
        run = 0
    if run:
        # Every coefficient left is zero, so one EOB ends the block whatever the
        # run length: EOB already means "the rest of this block is zero". ZRL is
        # only needed when a nonzero coefficient follows sixteen zeros.
        code = ac_table.code(EOB)
        events.append(AcEvent(EOB, 0, 0, None, "", code))
        pieces.append(code)

    return BlockEntropy(component, row, column, zigzag, dc, previous_dc, difference,
                        dc_size, dc_amplitude, dc_code, tuple(events), "".join(pieces))


class _Reader:
    """Reads bits left to right and decodes symbols with the standard tables."""

    def __init__(self, bits: str, *, component: int):
        if not isinstance(bits, str) or set(bits) - {"0", "1"}:
            raise EntropyCodingError("A JPEG bit stream must be a binary string.")
        self.bits = bits
        self.position = 0
        self.component = component
        self.dc_table, self.ac_table = tables_for(component)
        self._dc_by_code = {word: symbol for symbol, word in self.dc_table.codes.items()}
        self._ac_by_code = {word: symbol for symbol, word in self.ac_table.codes.items()}

    def take(self, count: int) -> str:
        """Read a fixed number of bits."""
        if self.position + count > len(self.bits):
            raise EntropyCodingError("The bit stream ended in the middle of a symbol.")
        chunk = self.bits[self.position:self.position + count]
        self.position += count
        return chunk

    def _symbol(self, lookup: dict[str, int], name: str) -> int:
        return self._symbol_with_code(lookup, name)[0]

    def _symbol_with_code(self, lookup: dict[str, int], name: str) -> tuple[int, str]:
        """Read one Huffman code and return the symbol with the code it came from."""
        word = ""
        for _ in range(16):
            word += self.take(1)
            if word in lookup:
                return lookup[word], word
        raise EntropyCodingError(f"The bit stream does not start with a {name} code.")

    def dc_symbol(self) -> tuple[int, str]:
        """Read the DC size symbol and the code it came from."""
        return self._symbol_with_code(self._dc_by_code, "DC")

    def ac_symbol_with_code(self) -> tuple[int, str]:
        """Read one AC symbol and the code it came from."""
        return self._symbol_with_code(self._ac_by_code, "AC")

    def dc_difference(self) -> int:
        """Read the DC SIZE symbol and the difference it carries."""
        size = self._symbol(self._dc_by_code, "DC")
        if size == 0:
            return 0
        return amplitude_value(self.take(size))

    def ac_symbol(self) -> int:
        """Read one AC symbol."""
        return self._symbol(self._ac_by_code, "AC")


def decode_block(bits: str, *, component: int = 0, previous_dc: int = 0,
                 row: int = 0, column: int = 0) -> tuple[DecodedBlock, int]:
    """Decode one block and return it with the bit position after it."""
    reader = _Reader(bits, component=component)
    return _decode_with(reader, previous_dc=previous_dc, row=row, column=column)


def _decode_with(reader: _Reader, *, previous_dc: int, row: int = 0,
                 column: int = 0) -> tuple[DecodedBlock, int]:
    start = reader.position
    difference = reader.dc_difference()
    coefficients = [difference + previous_dc]
    symbols = [magnitude_category(difference)]
    while len(coefficients) < 64:
        symbol = reader.ac_symbol()
        symbols.append(symbol)
        if symbol == EOB:
            break
        run = symbol >> 4
        size = symbol & 0x0F
        if size == 0:
            if run != MAX_RUN:
                raise EntropyCodingError("An AC symbol with size zero must be ZRL.")
            coefficients.extend([0] * 16)
            if len(coefficients) > 64:
                raise EntropyCodingError("A zero run crosses the end of the block.")
            continue
        if len(coefficients) + run > 63:
            raise EntropyCodingError("A zero run crosses the end of the block.")
        coefficients.extend([0] * run)
        coefficients.append(amplitude_value(reader.take(size)))
    if len(coefficients) > 64:
        raise EntropyCodingError("A block decoded to more than 64 coefficients.")
    coefficients.extend([0] * (64 - len(coefficients)))
    block = DecodedBlock(reader.component, row, column, difference, coefficients[0],
                         tuple(symbols), tuple(coefficients), reader.position - start)
    return block, reader.position


# --------------------------------------------------------------------------- #
# a whole component, and the round trip
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ComponentEntropy:
    """Every block of one component, coded, and the stream they make together."""

    component: int
    blocks: tuple[BlockEntropy, ...]

    @property
    def bits(self) -> str:
        """The component's bit stream."""
        return "".join(block.bits for block in self.blocks)

    @property
    def symbol_count(self) -> int:
        """Symbols written, DC symbols included."""
        return sum(block.symbol_count for block in self.blocks)

    @property
    def byte_count(self) -> int:
        """Bytes the stream occupies, rounded up."""
        return (len(self.bits) + 7) // 8


def encode_component(blocks, *, component: int) -> ComponentEntropy:
    """Code every block of one component, carrying the DC difference forward."""
    previous = 0
    coded = []
    for index, values in enumerate(blocks):
        block = encode_block(values, component=component, previous_dc=previous,
                             row=index, column=0)
        coded.append(block)
        previous = block.dc
    return ComponentEntropy(component, tuple(coded))


def measure_component(blocks, *, component: int) -> tuple[int, int, int]:
    """Count a component's blocks, symbols and bits without keeping every block."""
    previous = 0
    count = symbols = bits = 0
    for values in blocks:
        block = encode_block(values, component=component, previous_dc=previous)
        count += 1
        symbols += block.symbol_count
        bits += len(block.bits)
        previous = block.dc
    return count, symbols, bits


def decode_component(bits: str, block_count: int, *, component: int) -> tuple[DecodedBlock, ...]:
    """Decode a component's stream back into its blocks."""
    if type(block_count) is not int or block_count < 0:
        raise EntropyCodingError("The block count must be a nonnegative integer.")
    reader = _Reader(bits, component=component)
    previous = 0
    decoded = []
    for index in range(block_count):
        block, _ = _decode_with(reader, previous_dc=previous, row=index)
        decoded.append(block)
        previous = block.dc
    if reader.position != len(bits):
        raise EntropyCodingError(
            f"{len(bits) - reader.position} bits are left over after the last block.")
    return tuple(decoded)


def zigzag_blocks(quantized_blocks):
    """Turn 8x8 quantised coefficient grids into zigzag sequences.

    The image codec keeps each block as an 8x8 grid; this module works in the
    order the standard transmits, so the grid is read along the zigzag path.
    """
    from .image_codec import _Z

    for block in quantized_blocks:
        yield tuple(int(value) for value in block[_Z])


def round_trip(blocks, *, component: int = 0) -> tuple[ComponentEntropy, tuple[DecodedBlock, ...]]:
    """Code a component and decode it back, for the exactness check."""
    coded = encode_component(blocks, component=component)
    return coded, decode_component(coded.bits, len(coded.blocks), component=component)


__all__ = [
    "AC_CHROMINANCE", "AC_LUMINANCE", "AcEvent", "BlockEntropy", "ComponentEntropy",
    "DC_CHROMINANCE", "DC_LUMINANCE", "DecodedBlock", "EOB", "EntropyCodingError",
    "HuffmanTable", "ImageDecodeError", "MAX_RUN", "TABLES", "ZRL", "amplitude_bits",
    "amplitude_value", "decode_block", "decode_component", "encode_block",
    "encode_component", "magnitude_category", "measure_component", "round_trip", "run_size_symbol",
    "symbol_text", "tables_for", "zigzag_blocks",
]

"""Lossless Shannon-Fano, Shannon and Huffman coding of Unicode text."""

from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate
from math import fsum, log2
from typing import Literal

from .prefix import (
    DEFAULT_PREFIX_LIMITS,
    PrefixLimits,
    build_huffman_codebook,
    decode_prefix,
    validate_prefix_codebook_limits,
)

type TextAlgorithm = Literal["shannon-fano", "huffman"]


@dataclass(frozen=True, slots=True)
class TextStatistics:
    """Source sizes and metrics. Entropy and average length use bits/code point."""

    frequencies: dict[str, int]
    probabilities: dict[str, float]
    entropy: float | None
    average_code_length: float | None
    efficiency: float | None
    utf8_size_bytes: int
    payload_size_bits: int


@dataclass(frozen=True, slots=True)
class TextEncoding:
    """Encoded text, receiver inputs, and source coding statistics."""

    algorithm: TextAlgorithm
    codebook: dict[str, str]
    encoded_bits: str
    symbol_count: int
    statistics: TextStatistics


@dataclass(frozen=True, slots=True)
class TextRoundTrip:
    """The source encoding and the text recovered by the decoder."""

    encoding: TextEncoding
    decoded_text: str


def decode_utf8(data: bytes) -> str:
    """Decode strict UTF-8, consuming one optional leading BOM."""
    return data.decode("utf-8-sig")


def symbol_frequencies(text: str) -> dict[str, int]:
    """Count every Unicode code point, including whitespace and line breaks."""
    return dict(Counter(text))


def symbol_probabilities(frequencies: Mapping[str, int]) -> dict[str, float]:
    """Divide each positive integer count by the total, or return an empty map."""
    if any(type(count) is not int or count <= 0 for count in frequencies.values()):
        raise ValueError("Frequencies must be positive integers.")
    total = sum(frequencies.values())
    return {symbol: count / total for symbol, count in frequencies.items()}


@dataclass(frozen=True, slots=True)
class SplitStep:
    """One division of the Shannon-Fano construction.

    The group is already in decreasing-probability order and the cut is the
    boundary whose two sides have the closest totals. The upper side takes bit
    0 and the lower side bit 1, and each side is then divided in turn.
    """

    number: int
    depth: int
    symbols: tuple[str, ...]
    upper_symbols: tuple[str, ...]
    lower_symbols: tuple[str, ...]
    upper_weight: int
    lower_weight: int

    @property
    def weight(self) -> int:
        """Total count of the group being divided."""
        return self.upper_weight + self.lower_weight


@dataclass(frozen=True, slots=True)
class StepGroup:
    """Rows of the coding table that share one bit at one level.

    ``start`` and ``end`` index the frequency-ordered symbol list, so the
    dashboard can draw the group as a box around those rows.
    """

    level: int
    start: int
    end: int
    bit: str


@dataclass(frozen=True, slots=True)
class ShannonFanoTree:
    """The ordered symbols, the division history, and the code the divisions produced."""

    symbols: tuple[str, ...]
    splits: tuple[SplitStep, ...]
    codes: dict[str, str]

    @property
    def level_count(self) -> int:
        """Number of coding-step columns the table needs."""
        return max((len(word) for word in self.codes.values()), default=0)

    def steps(self, index: int) -> tuple[str, ...]:
        """Bits given to one symbol at each level, blank once it is resolved."""
        return tuple(self.codes[self.symbols[index]])

    def word(self, index: int) -> str:
        """Codeword of one symbol, with the single-symbol case written as 0."""
        return self.codes[self.symbols[index]]

    def codewords(self) -> dict[str, str]:
        """Every symbol's codeword."""
        return dict(self.codes)

    @property
    def groups(self) -> tuple[StepGroup, ...]:
        """Every run of rows that shares one bit at one level.

        A row whose codeword is shorter than the level is already resolved and
        ends the run, so a box never spans rows that do not share the bit.
        """
        groups = []
        for level in range(1, self.level_count + 1):
            start = None
            bit = ""
            for index, symbol in enumerate(self.symbols):
                word = self.codes[symbol]
                current = word[level - 1] if len(word) >= level else None
                if start is not None and current == bit:
                    continue
                if start is not None:
                    groups.append(StepGroup(level, start, index, bit))
                    start = None
                if current is not None:
                    start, bit = index, current
            if start is not None:
                groups.append(StepGroup(level, start, len(self.symbols), bit))
        return tuple(groups)

    def groups_at(self, level: int) -> tuple[StepGroup, ...]:
        """Every group at one level, in symbol order."""
        return tuple(group for group in self.groups if group.level == level)


def _ordered_by_probability(frequencies: Mapping[str, int]) -> list[str]:
    """Sort the symbols from the most to the least frequent."""
    return sorted(frequencies, key=lambda symbol: (-frequencies[symbol], symbol))


def _closest_cut(weights: list[int]) -> int:
    """Number of symbols the upper group takes, at the closest split of the totals.

    Every nonempty cut of the ordered group is compared, and the one whose two
    sides differ least wins. When two cuts are equally close the earliest one
    wins, which keeps the more probable symbols in the smaller upper group.
    """
    total = sum(weights)
    running = list(accumulate(weights))
    # The first cut whose upper side reaches half the total, and the cut below
    # it, are the only two candidates for the closest split.
    index = bisect_left(running, total, key=lambda value: 2 * value)
    candidates = [cut for cut in (index, index + 1) if 1 <= cut <= len(weights) - 1]
    return min(candidates, key=lambda cut: (abs(total - 2 * running[cut - 1]), cut))


def _divide_groups(frequencies: Mapping[str, int], symbols: list[str]):
    """Divide each ordered group in two until every group holds one symbol.

    The upper group is divided before the lower one, so the steps come out in
    the order the recursion visits them, and the codeword of a symbol is the
    path of 0 and 1 bits the divisions gave it.
    """
    codes: dict[str, str] = {}
    splits = []
    pending = [(tuple(symbols), "")] if symbols else []
    while pending:
        group, word = pending.pop()
        if len(group) == 1:
            codes[group[0]] = word or "0"
            continue
        cut = _closest_cut([frequencies[symbol] for symbol in group])
        upper, lower = group[:cut], group[cut:]
        splits.append(SplitStep(len(splits) + 1, len(word) + 1, group, upper, lower,
                                sum(frequencies[symbol] for symbol in upper),
                                sum(frequencies[symbol] for symbol in lower)))
        pending.append((lower, word + "1"))
        pending.append((upper, word + "0"))
    return tuple(splits), codes


def shannon_fano_tree(frequencies: Mapping[str, int]) -> ShannonFanoTree:
    """Return the ordered symbols, every division, and the resulting code."""
    if any(type(count) is not int or count <= 0 for count in frequencies.values()):
        raise ValueError("Frequencies must be positive integers.")
    symbols = _ordered_by_probability(frequencies)
    splits, codes = _divide_groups(frequencies, symbols)
    return ShannonFanoTree(tuple(symbols), splits, codes)


def self_information(probability: float) -> float | None:
    """Return I = log2(1/p) in bits, or None for a probability of zero."""
    if not 0 < probability <= 1:
        return None
    return log2(1 / probability)


def build_shannon_fano_codebook(frequencies: Mapping[str, int]) -> dict[str, str]:
    """Build the code by splitting every ordered group at its closest totals."""
    return dict(shannon_fano_tree(frequencies).codes)


def _calculate_statistics(
    frequencies: dict[str, int],
    utf8_size_bytes: int,
    payload_size_bits: int,
) -> TextStatistics:
    probabilities = symbol_probabilities(frequencies)
    entropy = average_length = efficiency = None
    if frequencies:
        entropy = fsum(-p * log2(p) for p in probabilities.values())
        # The payload length is the sum of each codeword length times its count.
        average_length = payload_size_bits / sum(frequencies.values())
        efficiency = entropy / average_length
    return TextStatistics(
        frequencies=frequencies,
        probabilities=probabilities,
        entropy=entropy,
        average_code_length=average_length,
        efficiency=efficiency,
        utf8_size_bytes=utf8_size_bytes,
        payload_size_bits=payload_size_bits,
    )


def encode_text(
    text: str, algorithm: TextAlgorithm, *, prefix_limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> TextEncoding:
    """Encode a string using a codebook within the receiver's resource limits."""
    if algorithm == "shannon-fano":
        build_codebook = build_shannon_fano_codebook
    elif algorithm == "huffman":
        build_codebook = build_huffman_codebook
    else:
        raise ValueError(f"Unknown text coding algorithm: {algorithm!r}.")

    utf8_size_bytes = len(text.encode("utf-8"))
    frequencies = symbol_frequencies(text)
    prefix_limits.check_symbol_count(len(frequencies))
    codebook = build_codebook(frequencies)
    validate_prefix_codebook_limits(codebook, limits=prefix_limits)
    bits = "".join(codebook[symbol] for symbol in text)
    statistics = _calculate_statistics(frequencies, utf8_size_bytes, len(bits))
    return TextEncoding(algorithm, codebook, bits, len(text), statistics)


def decode_text(
    bits: str,
    codebook: Mapping[str, str],
    expected_symbol_count: int,
    *,
    prefix_limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> str:
    """Recover text using only the received bits, codebook, and code-point count."""
    if type(expected_symbol_count) is not int or expected_symbol_count < 0:
        raise ValueError("Expected code-point count must be a nonnegative integer.")
    prefix_limits.check_symbol_count(len(codebook))
    for symbol in codebook:
        if not isinstance(symbol, str) or len(symbol) != 1:
            raise ValueError("Text codebook symbols must be single Unicode code points.")
        if 0xD800 <= ord(symbol) <= 0xDFFF:
            raise ValueError("Text codebook symbols must not contain Unicode surrogates.")
    if expected_symbol_count == 0 and codebook:
        raise ValueError("Empty text requires an empty codebook.")
    if len(codebook) == 1 and next(iter(codebook.values())) != "0":
        raise ValueError("A single-symbol text codebook must use codeword 0.")
    return "".join(decode_prefix(bits, codebook, expected_symbol_count, limits=prefix_limits))


def decode_text_lenient(
    bits: str,
    codebook: Mapping[str, str],
    expected_symbol_count: int,
    *,
    prefix_limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> tuple[str, str | None]:
    """Decode as much text as the received bits allow and say what stopped it.

    Used only to preview a frame that failed its checks. Unlike decode_text it
    never raises for a damaged payload: it keeps every symbol it could read and
    returns a note describing the damage, or None when the payload was intact.
    """
    if type(expected_symbol_count) is not int or expected_symbol_count < 0:
        raise ValueError("Expected code-point count must be a nonnegative integer.")
    prefix_limits.check_symbol_count(len(codebook))
    for symbol in codebook:
        if not isinstance(symbol, str) or len(symbol) != 1:
            raise ValueError("Text codebook symbols must be single Unicode code points.")
    if expected_symbol_count == 0 and codebook:
        return "", "Empty text but the codebook is not empty."
    if not codebook:
        return "", None

    by_word = {word: symbol for symbol, word in codebook.items()}
    longest = max(len(word) for word in by_word)
    decoded: list[str] = []
    buffer = ""
    note = None
    for bit in bits:
        if bit not in "01":
            note = "Payload contains a bit other than 0 or 1."
            break
        buffer += bit
        if buffer in by_word:
            decoded.append(by_word[buffer])
            buffer = ""
            if len(decoded) == expected_symbol_count:
                break
        elif len(buffer) > longest:
            note = f"Undecodable prefix after {len(decoded)} symbols."
            break
    if note is None:
        if len(decoded) < expected_symbol_count:
            note = f"Payload ended after {len(decoded)} of {expected_symbol_count} symbols."
        elif buffer:
            note = "Trailing bits after the last symbol."
    return "".join(decoded), note


def round_trip_text(
    text: str, algorithm: TextAlgorithm, *, prefix_limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> TextRoundTrip:
    """Encode and decode text for a clean source coding round trip."""
    encoding = encode_text(text, algorithm, prefix_limits=prefix_limits)
    decoded = decode_text(
        encoding.encoded_bits, encoding.codebook, encoding.symbol_count, prefix_limits=prefix_limits,
    )
    return TextRoundTrip(encoding, decoded)

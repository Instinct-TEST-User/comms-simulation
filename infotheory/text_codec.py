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
class MergeStep:
    """One merge of the Shannon-Fano construction.

    The two nodes with the smallest totals are joined, and the merged node
    carries their sum. The first node listed is the one that keeps the upper
    row, which is the row the code gives the 0 branch to.
    """

    number: int
    first_symbols: tuple[str, ...]
    second_symbols: tuple[str, ...]
    first_weight: int
    second_weight: int
    total: int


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
    """The ordered symbols, the merge history, and the code the merges produced."""

    symbols: tuple[str, ...]
    merges: tuple[MergeStep, ...]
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


def _merge_nodes(frequencies: Mapping[str, int]):
    """Sort by decreasing frequency, then join the two smallest nodes.

    This is the method the written solutions use: the symbols are written in
    one column from the most to the least frequent, the two smallest totals are
    joined, and the merged total is written as a new row at the bottom of the
    column. On a tie the row that comes first keeps its place, which is what
    decides both which two nodes are picked and which of them takes the 0
    branch. The merged row is appended, so a tie against it goes to the
    original rows above it.
    """
    symbols = sorted(frequencies, key=lambda symbol: (-frequencies[symbol], symbol))
    nodes = [{"weight": frequencies[symbol], "symbols": (symbol,), "zero": None, "one": None}
             for symbol in symbols]
    merges = []
    while len(nodes) > 1:
        smallest = sorted(range(len(nodes)), key=lambda index: (nodes[index]["weight"], index))
        first, second = sorted(smallest[:2])
        upper, lower = nodes[first], nodes[second]
        merged = {"weight": upper["weight"] + lower["weight"],
                  "symbols": upper["symbols"] + lower["symbols"],
                  "zero": upper, "one": lower}
        merges.append(MergeStep(len(merges) + 1, upper["symbols"], lower["symbols"],
                                upper["weight"], lower["weight"], merged["weight"]))
        nodes = [node for index, node in enumerate(nodes) if index not in (first, second)]
        nodes.append(merged)
    return tuple(symbols), tuple(merges), (nodes[0] if nodes else None)


def _codes_from_root(root) -> dict[str, str]:
    """Read every codeword off the merged tree: 0 for the upper child, 1 for the lower."""
    if root is None:
        return {}
    if root["zero"] is None:
        return {root["symbols"][0]: "0"}
    codes = {}
    pending = [(root, "")]
    while pending:
        node, word = pending.pop()
        if node["zero"] is None:
            codes[node["symbols"][0]] = word
            continue
        pending.append((node["one"], word + "1"))
        pending.append((node["zero"], word + "0"))
    return codes


def shannon_fano_tree(frequencies: Mapping[str, int]) -> ShannonFanoTree:
    """Return the ordered symbols, every merge, and the resulting code."""
    if any(type(count) is not int or count <= 0 for count in frequencies.values()):
        raise ValueError("Frequencies must be positive integers.")
    symbols, merges, root = _merge_nodes(frequencies)
    return ShannonFanoTree(symbols, merges, _codes_from_root(root))


def self_information(probability: float) -> float | None:
    """Return I = log2(1/p) in bits, or None for a probability of zero."""
    if not 0 < probability <= 1:
        return None
    return log2(1 / probability)


def build_shannon_fano_codebook(frequencies: Mapping[str, int]) -> dict[str, str]:
    """Build the code by merging the two smallest totals until one node is left."""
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

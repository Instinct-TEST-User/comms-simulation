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

type TextAlgorithm = Literal["shannon-fano", "huffman", "shannon"]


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


def build_shannon_fano_codebook(frequencies: Mapping[str, int]) -> dict[str, str]:
    """Split frequency-sorted symbols at the earliest best cumulative boundary."""
    if any(type(count) is not int or count <= 0 for count in frequencies.values()):
        raise ValueError("Frequencies must be positive integers.")
    if not frequencies:
        return {}

    symbols = sorted(frequencies, key=lambda symbol: (-frequencies[symbol], symbol))
    cumulative = list(accumulate((frequencies[symbol] for symbol in symbols), initial=0))
    codebook = {}
    pending = [(0, len(symbols), "")]
    while pending:
        start, end, word = pending.pop()
        if end - start == 1:
            codebook[symbols[start]] = word or "0"
            continue

        # Cumulative counts increase, so only the split found by bisect_left
        # and its predecessor can be closest to the midpoint. Candidates are
        # in boundary order, so min keeps the earlier split on a tie.
        twice_midpoint = cumulative[start] + cumulative[end]
        crossing = bisect_left(cumulative, (twice_midpoint + 1) // 2, start + 1, end)
        candidates = range(max(start + 1, crossing - 1), min(end - 1, crossing) + 1)
        split = min(candidates, key=lambda index: abs(2 * cumulative[index] - twice_midpoint))
        pending.append((split, end, word + "1"))
        pending.append((start, split, word + "0"))
    return codebook


def build_shannon_codebook(frequencies: Mapping[str, int]) -> dict[str, str]:
    """Shannon code: length ceil(-log2 p), bits from the symbol's cumulative probability.

    Symbols are ordered by decreasing probability, then by code point. Each
    codeword is the start of the binary expansion of the total probability of
    the symbols before it. Because the length satisfies 2**-length <= p, the
    codeword interval never crosses the symbol's own probability interval, so
    the code is prefix-free. The arithmetic is exact: lengths come from integer
    comparisons and the bits come from repeated doubling of the remainder.
    """
    if any(type(count) is not int or count <= 0 for count in frequencies.values()):
        raise ValueError("Frequencies must be positive integers.")
    if not frequencies:
        return {}

    total = sum(frequencies.values())
    codebook: dict[str, str] = {}
    cumulative = 0
    for symbol in sorted(frequencies, key=lambda symbol: (-frequencies[symbol], symbol)):
        count = frequencies[symbol]
        if count == total:
            # A single symbol carries no information; one bit is used so the
            # codebook stays a valid prefix code with a nonempty codeword.
            codebook[symbol] = "0"
            continue
        length = 0
        while (count << length) < total:
            length += 1
        remainder = cumulative
        bits = []
        for _ in range(length):
            remainder <<= 1
            if remainder >= total:
                bits.append("1")
                remainder -= total
            else:
                bits.append("0")
        codebook[symbol] = "".join(bits)
        cumulative += count
    return codebook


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
    elif algorithm == "shannon":
        build_codebook = build_shannon_codebook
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

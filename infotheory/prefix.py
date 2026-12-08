"""Huffman codebook construction and strict decoding of prefix codes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush


class PrefixDecodeError(ValueError):
    """A prefix codebook or encoded payload violates the decoder contract."""


@dataclass(frozen=True, slots=True)
class PrefixLimits:
    """Local limits on symbol count, codeword length, and estimated trie nodes."""

    max_symbols: int = 8_192
    max_codeword_bits: int = 4_096
    max_trie_nodes: int = 65_536

    def __post_init__(self) -> None:
        for name in ("max_symbols", "max_codeword_bits", "max_trie_nodes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

    def check_symbol_count(self, count: int) -> None:
        """Raise ValueError if a codebook would exceed the symbol budget."""
        if count > self.max_symbols:
            raise PrefixDecodeError(f"Codebook exceeds the limit of {self.max_symbols} symbols.")


DEFAULT_PREFIX_LIMITS = PrefixLimits()


def validate_prefix_codebook_limits[Symbol](
    codebook: Mapping[Symbol, str], *, limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> None:
    """Check resource limits without building the decoding trie."""
    limits.check_symbol_count(len(codebook))
    # Each bit can add at most one node. Include the root in the estimate.
    node_upper_bound = 1
    for word in codebook.values():
        if not isinstance(word, str):
            raise PrefixDecodeError("Codewords must be nonempty binary strings.")
        if len(word) > limits.max_codeword_bits:
            raise PrefixDecodeError(f"Codeword exceeds the limit of {limits.max_codeword_bits} bits.")
        node_upper_bound += len(word)
        if node_upper_bound > limits.max_trie_nodes:
            raise PrefixDecodeError(f"Codebook trie node estimate exceeds the limit of {limits.max_trie_nodes} nodes.")


@dataclass(slots=True)
class _Leaf[Symbol]:
    symbol: Symbol


@dataclass(slots=True)
class _HuffmanBranch[Symbol]:
    zero: _Leaf[Symbol] | _HuffmanBranch[Symbol]
    one: _Leaf[Symbol] | _HuffmanBranch[Symbol]


def build_huffman_codebook[Symbol](
    frequencies: Mapping[Symbol, int],
    *,
    symbol_order_key: Callable[[Symbol], object] | None = None,
) -> dict[Symbol, str]:
    """Build a codebook from positive integer counts.

    Use natural symbol order by default. For symbols without a natural order,
    supply a key that returns mutually orderable values. Merge by frequency,
    smallest subtree key, then node creation order. Create leaves with equal
    keys in input mapping order. Assign 0 to the larger subtree, and keep the
    first child popped on 0 when the two counts are equal. An empty alphabet
    yields an empty codebook and a singleton uses codeword 0.
    """
    if any(type(count) is not int or count <= 0 for count in frequencies.values()):
        raise ValueError("Frequencies must be positive integers.")
    if not frequencies:
        return {}

    ordered_symbols = [
        (symbol, symbol if symbol_order_key is None else symbol_order_key(symbol))
        for symbol in frequencies
    ]
    heap: list[tuple[int, int, int, _Leaf[Symbol] | _HuffmanBranch[Symbol]]] = []
    try:
        ordered_symbols.sort(key=lambda entry: entry[1])
        rank = 0
        previous_key = ordered_symbols[0][1]
        for creation_order, (symbol, key) in enumerate(ordered_symbols):
            # Equal keys share a rank so node creation order breaks remaining ties.
            if creation_order and key != previous_key:
                if not previous_key < key:
                    raise TypeError("Distinct ordering values must be strictly ordered.")
                rank += 1
            heap.append((frequencies[symbol], rank, creation_order, _Leaf(symbol)))
            previous_key = key
    except TypeError as error:
        if symbol_order_key is None:
            raise TypeError(
                "Huffman symbols must be mutually orderable. Supply symbol_order_key."
            ) from error
        raise TypeError("symbol_order_key must return mutually orderable values.") from error

    heapify(heap)
    creation_order = len(heap)
    while len(heap) > 1:
        first_count, first_rank, _, first = heappop(heap)
        second_count, second_rank, _, second = heappop(heap)
        branch = (
            _HuffmanBranch(first, second)
            if first_count == second_count
            else _HuffmanBranch(second, first)
        )
        heappush(heap, (
            first_count + second_count,
            min(first_rank, second_rank),
            creation_order,
            branch,
        ))
        creation_order += 1

    codebook = {}
    pending = [(heap[0][3], "")]
    while pending:
        node, word = pending.pop()
        if isinstance(node, _Leaf):
            codebook[node.symbol] = word or "0"
        else:
            pending.append((node.one, word + "1"))
            pending.append((node.zero, word + "0"))
    return codebook


@dataclass(slots=True)
class _PrefixNode[Symbol]:
    children: dict[str, _PrefixNode[Symbol] | _Leaf[Symbol]] = field(default_factory=dict)


def _build_prefix_tree[Symbol](
    codebook: Mapping[Symbol, str], limits: PrefixLimits,
) -> _PrefixNode[Symbol]:
    validate_prefix_codebook_limits(codebook, limits=limits)
    root: _PrefixNode[Symbol] = _PrefixNode()
    for symbol, word in codebook.items():
        if not isinstance(word, str) or not word or set(word) - {"0", "1"}:
            raise PrefixDecodeError("Codewords must be nonempty binary strings.")

        node = root
        for bit in word[:-1]:
            child = node.children.get(bit)
            if isinstance(child, _Leaf):
                raise PrefixDecodeError("A codeword is a prefix of another codeword.")
            if child is None:
                child = _PrefixNode()
                node.children[bit] = child
            node = child

        last_bit = word[-1]
        if last_bit in node.children:
            raise PrefixDecodeError("Codewords must be unique and prefix-free.")
        node.children[last_bit] = _Leaf(symbol)
    return root


def validate_prefix_codebook[Symbol](
    codebook: Mapping[Symbol, str], *, limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> None:
    """Check resource limits and require unique, binary, prefix-free codewords."""
    _build_prefix_tree(codebook, limits)


@dataclass(slots=True)
class PrefixReader[Symbol]:
    """Read one codeword at a time from a stream that also carries raw bits."""

    root: _PrefixNode[Symbol]

    @classmethod
    def from_codebook(
        cls, codebook: Mapping[Symbol, str], *, limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
    ) -> PrefixReader[Symbol]:
        return cls(_build_prefix_tree(codebook, limits))

    def read(self, bits: str, start: int) -> tuple[Symbol, int]:
        """Decode the codeword beginning at start; return the symbol and the next index."""
        if not isinstance(bits, str):
            raise PrefixDecodeError("Payload must be a binary string.")
        node = self.root
        for index in range(start, len(bits)):
            bit = bits[index]
            if bit not in "01":
                raise PrefixDecodeError("Payload contains a bit other than 0 or 1.")
            child = node.children.get(bit)
            if child is None:
                raise PrefixDecodeError("Payload contains an invalid codeword prefix.")
            if isinstance(child, _Leaf):
                return child.symbol, index + 1
            node = child
        raise PrefixDecodeError("Payload ends with an incomplete codeword.")


def decode_prefix[Symbol](
    bits: str,
    codebook: Mapping[Symbol, str],
    expected_symbol_count: int | None = None,
    *,
    limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> list[Symbol]:
    """Decode a binary string and enforce the exact count when supplied.

    Raise ValueError for oversized or malformed codebooks, invalid bits or prefixes,
    incomplete codewords, and payloads that disagree with the supplied count.
    """
    return list(iter_decode_prefix(bits, codebook, expected_symbol_count, limits=limits))


def iter_decode_prefix[Symbol](
    bits: str,
    codebook: Mapping[Symbol, str],
    expected_symbol_count: int | None = None,
    *,
    max_decoded_symbols: int | None = None,
    limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> Iterator[Symbol]:
    """Yield decoded symbols, rejecting a symbol beyond the optional maximum.

    Validation takes place during iteration. Exhaust the iterator to validate
    the entire payload, including incomplete codewords and the exact count.
    """
    if not isinstance(bits, str):
        raise PrefixDecodeError("Payload must be a binary string.")
    if expected_symbol_count is not None and (
        type(expected_symbol_count) is not int or expected_symbol_count < 0
    ):
        raise PrefixDecodeError("Expected symbol count must be a nonnegative integer.")
    if max_decoded_symbols is not None and (
        type(max_decoded_symbols) is not int or max_decoded_symbols < 0
    ):
        raise PrefixDecodeError("Maximum decoded symbol count must be a nonnegative integer.")

    root = _build_prefix_tree(codebook, limits)
    node = root
    decoded_count = 0
    for bit in bits:
        if bit not in "01":
            raise PrefixDecodeError("Payload contains a bit other than 0 or 1.")
        if decoded_count == expected_symbol_count:
            raise PrefixDecodeError("Extra bits after the expected number of symbols.")

        child = node.children.get(bit)
        if child is None:
            raise PrefixDecodeError("Payload contains an invalid codeword prefix.")
        if isinstance(child, _Leaf):
            if decoded_count == max_decoded_symbols:
                raise PrefixDecodeError("Payload exceeds the maximum decoded symbol count.")
            decoded_count += 1
            node = root
            yield child.symbol
        else:
            node = child

    if node is not root:
        raise PrefixDecodeError("Payload ends with an incomplete codeword.")
    if expected_symbol_count is not None and decoded_count != expected_symbol_count:
        raise PrefixDecodeError("Decoded symbol count does not match the expected count.")

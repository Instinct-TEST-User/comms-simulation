"""Huffman codebook construction and strict decoding of prefix codes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field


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


@dataclass(frozen=True, slots=True)
class HuffmanNode[Symbol]:
    """One node of a Huffman tree, with the merged weight it carries.

    A leaf holds a symbol; a branch holds its zero child and its one child.
    ``order`` is the creation order, which is what breaks ties between equal
    weights in the builder.
    """

    weight: int
    order: int
    symbol: Symbol | None = None
    zero: "HuffmanNode[Symbol] | None" = None
    one: "HuffmanNode[Symbol] | None" = None

    @property
    def is_leaf(self) -> bool:
        """Whether this node is a leaf of the tree."""
        return self.symbol is not None

    def children(self) -> tuple["HuffmanNode[Symbol] | None", "HuffmanNode[Symbol] | None"]:
        """The zero child and the one child, in that order."""
        return self.zero, self.one

    def leaves(self) -> Iterator[tuple[Symbol, str]]:
        """Yield every (symbol, codeword) pair below this node, in code order."""
        pending = [(self, "")]
        while pending:
            node, word = pending.pop()
            if node.is_leaf:
                yield node.symbol, word or "0"
                continue
            pending.append((node.one, word + "1"))
            pending.append((node.zero, word + "0"))


@dataclass(frozen=True, slots=True)
class MergeStep[Symbol]:
    """One merge of the list method, with the column it leaves behind."""

    step: int
    upper: HuffmanNode[Symbol]
    lower: HuffmanNode[Symbol]
    parent: HuffmanNode[Symbol]
    column: tuple[HuffmanNode[Symbol], ...]


def _build[Symbol](
    frequencies: Mapping[Symbol, int],
    symbol_order_key: Callable[[Symbol], object] | None,
) -> tuple[HuffmanNode[Symbol] | None, list[MergeStep[Symbol]]]:
    """Run the merge on a written-out column and keep every step.

    The column is kept the way the course writes it: most probable at the top.
    Every merge takes the two entries at the bottom, and the new total is
    written above any entry that already holds the same probability, while the
    entries already there keep their order. The larger of the two merged
    entries takes the upper branch, which is 0, and the smaller takes the lower
    branch, 1. When the two are equal the one that sits higher in the column is
    the first selected, so it takes the upper branch.
    """
    if any(type(count) is not int or count <= 0 for count in frequencies.values()):
        raise ValueError("Frequencies must be positive integers.")
    if not frequencies:
        return None, []

    key = (lambda symbol: symbol) if symbol_order_key is None else symbol_order_key
    try:
        by_symbol = sorted(frequencies, key=key)
        keys = [key(symbol) for symbol in by_symbol]
        for earlier, later in zip(keys, keys[1:]):
            # Two different symbols must have a strict order, or the column
            # they are written in would depend on dictionary order.
            if earlier != later and not earlier < later:
                raise TypeError("symbol ordering is not strict")
    except TypeError as error:
        if symbol_order_key is None:
            raise TypeError(
                "Huffman symbols must be mutually orderable. Supply symbol_order_key."
            ) from error
        raise TypeError("symbol_order_key must return mutually orderable values.") from error
    # Sorting on the probability alone is stable, so equal probabilities keep
    # the symbol order they were listed in.
    ordered = sorted(by_symbol, key=lambda symbol: -frequencies[symbol])

    column = [HuffmanNode(frequencies[symbol], index, symbol)
              for index, symbol in enumerate(ordered)]
    steps: list[MergeStep[Symbol]] = []
    creation_order = len(column)
    while len(column) > 1:
        lower, upper = column[-1], column[-2]
        parent = HuffmanNode(upper.weight + lower.weight, creation_order, None, upper, lower)
        creation_order += 1
        del column[-2:]
        place = 0
        while place < len(column) and column[place].weight > parent.weight:
            place += 1
        column.insert(place, parent)
        steps.append(MergeStep(len(steps) + 1, upper, lower, parent, tuple(column)))
    return column[0], steps


def build_huffman_tree[Symbol](
    frequencies: Mapping[Symbol, int],
    *,
    symbol_order_key: Callable[[Symbol], object] | None = None,
) -> HuffmanNode[Symbol] | None:
    """Build the merge tree itself, with the same rule as the codebook.

    The dashboard draws this tree, so the tree and the codebook must agree:
    every leaf's codeword is the path of zero/one edges from the root.
    An empty alphabet yields None and a singleton yields a single leaf.
    """
    return _build(frequencies, symbol_order_key)[0]


def huffman_merges[Symbol](
    frequencies: Mapping[Symbol, int],
    *,
    symbol_order_key: Callable[[Symbol], object] | None = None,
) -> list[MergeStep[Symbol]]:
    """The merges in order, each with the column as it stands after the merge."""
    return _build(frequencies, symbol_order_key)[1]


def codebook_from_tree[Symbol](root: HuffmanNode[Symbol]) -> dict[Symbol, str]:
    """Read the codeword of every leaf off the tree."""
    return {symbol: word for symbol, word in root.leaves()}


def merge_order[Symbol](root: HuffmanNode[Symbol] | None) -> list[HuffmanNode[Symbol]]:
    """Return the internal nodes in the order the builder created them."""
    if root is None:
        return []
    pending, found = [root], []
    while pending:
        node = pending.pop()
        if node.is_leaf:
            continue
        found.append(node)
        pending.extend(child for child in node.children() if child is not None)
    return sorted(found, key=lambda node: node.order)


def build_huffman_codebook[Symbol](
    frequencies: Mapping[Symbol, int],
    *,
    symbol_order_key: Callable[[Symbol], object] | None = None,
) -> dict[Symbol, str]:
    """Build a codebook from positive integer counts.

    Use natural symbol order by default. For symbols without a natural order,
    supply a key that returns mutually orderable values. Write the column from
    the most to the least frequent symbol, and take the two lowest entries, so
    of two entries with the same probability the lower one comes first. The
    merged total is written above any existing entry of the same value. Assign
    0 to the entry that sits higher of the two, which is the larger subtree and,
    on an equal pair, the upper row. An empty alphabet yields an empty codebook
    and a singleton uses codeword 0.
    """
    root = build_huffman_tree(frequencies, symbol_order_key=symbol_order_key)
    return {} if root is None else codebook_from_tree(root)


@dataclass(slots=True)
class _Leaf[Symbol]:
    symbol: Symbol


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

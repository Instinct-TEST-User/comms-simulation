"""The text tab: source coding, the Hamming encoder, the channel and the decoders."""

from __future__ import annotations

from math import ceil, log2

import streamlit as st

from infotheory.hamming import encode_bits
from infotheory.prefix import build_huffman_tree, huffman_merges
from infotheory.text_codec import encode_text, shannon_fano_tree
from views import common
from views import html as H

MAX_TABLE_SYMBOLS = 40


def _decode_steps(bits: str, codebook: dict[str, str], *, limit: int = 24):
    """Read the received bits one codeword at a time, as the decoder does.

    Each step is (number, start bit index, code read, symbol, text so far). The
    walk stops at the limit or when the bits stop matching any codeword.
    """
    by_word = {word: symbol for symbol, word in codebook.items()}
    longest = max((len(word) for word in by_word), default=0)
    steps, buffer, start = [], "", 0
    for index, bit in enumerate(bits):
        buffer += bit
        if buffer in by_word:
            steps.append((len(steps) + 1, start, buffer, by_word[buffer]))
            buffer, start = "", index + 1
            if len(steps) >= limit:
                break
        elif len(buffer) > longest:
            break
    text, rows = "", []
    for number, begin, code, symbol in steps:
        text += symbol
        rows.append((number, begin, code, symbol, text))
    return rows


def _length_expression(counts: dict[str, int], codebook: dict[str, str]) -> str:
    """Write the average length grouped by code length, as the lecture does."""
    total = sum(counts.values())
    grouped: dict[int, float] = {}
    for symbol, count in counts.items():
        grouped[len(codebook[symbol])] = grouped.get(len(codebook[symbol]), 0.0) + count / total
    parts = " + ".join(f"{grouped[length]:.2f}×{length}" for length in sorted(grouped))
    average = sum(probability * length for length, probability in grouped.items())
    return f"{parts} = {average:.2f} bits/symbol"


def _summary(encoding) -> None:
    """Entropy, average length and efficiency for one code."""
    stats = encoding.statistics
    symbols = len(stats.frequencies)
    fixed = max(1, ceil(log2(symbols))) if symbols > 1 else 1
    common.metric_row((
        ("Entropy H", f"{stats.entropy:.4f}"),
        ("Average length L", f"{stats.average_code_length:.4f}"),
        ("Efficiency H/L", f"{stats.efficiency * 100:.2f}%"),
        (f"Fixed {fixed}-bit efficiency", f"{stats.entropy / fixed * 100:.2f}%"),
    ))
    st.caption(
        f"L = {_length_expression(stats.frequencies, encoding.codebook)}. "
        f"A fixed {fixed}-bit code would need {fixed} bits per symbol, an efficiency of "
        f"{stats.entropy / fixed * 100:.2f}%.")


def render(original: str, result, *, algorithm_key: str) -> None:
    """Draw the whole text tab for one transmission."""
    stats = result.source.statistics
    counts = dict(stats.frequencies)
    total = sum(counts.values()) or 1
    shannon_fano = encode_text(original, "shannon-fano")
    huffman = encode_text(original, "huffman")
    sf_tree = shannon_fano_tree(counts)
    huffman_tree = build_huffman_tree(counts) if counts else None
    selected = shannon_fano if algorithm_key == "shannon-fano" else huffman
    selected_name = "Shannon-Fano" if algorithm_key == "shannon-fano" else "Huffman"

    # 1. the message itself
    with st.container(key="text_input_summary"):
        st.subheader("Message")
        st.caption(f"{len(original):,} characters · {len(original.encode('utf-8')):,} bytes in "
                   f"UTF-8 · {len(counts):,} distinct symbols")
        st.html(H.text_panel(original))

    # 2. frequency table
    with st.container(key="text_frequency"):
        st.subheader("Symbol frequencies")
        ordered = sorted(counts, key=lambda symbol: (-counts[symbol], symbol))
        rows = []
        for rank, symbol in enumerate(ordered[:MAX_TABLE_SYMBOLS], start=1):
            probability = counts[symbol] / total
            rows.append((rank, symbol, counts[symbol], probability,
                         log2(1 / probability), selected.codebook[symbol]))
        st.html(H.frequency_table(rows))
        st.caption(
            "Sorted by count, highest first. Symbols with the same count keep character-code "
            "order, which is the order the code builders use, so the tables below match this "
            f"one. The codeword column is the {selected_name} code that is transmitted."
            + (f" Showing the {MAX_TABLE_SYMBOLS} most frequent of {len(ordered)} symbols."
               if len(ordered) > MAX_TABLE_SYMBOLS else ""))

    # 3. Shannon-Fano, only while it is the chosen algorithm
    if algorithm_key == "shannon-fano":
        with st.container(key="text_shannon_fano"):
            st.subheader("Shannon-Fano coding")
            st.caption(
                "Write the symbols in one column, most frequent first. Divide the column into two "
                "non-empty groups whose totals are as close as possible, give the upper group 0 and "
                "the lower group 1, then divide each group the same way until every group holds one "
                "symbol. When two divisions are equally close, the earlier cut wins, so the more "
                "probable symbols stay in the smaller upper group. Each codeword is the bits of the "
                "divisions that reached its symbol, read from the top of the recursion down. The table "
                "below shows the code; every division is listed underneath it.")
            st.html(f'<div class="tablewrap">{H.shannon_fano_table(sf_tree, counts, total)}</div>')
            st.markdown("**The divisions, in order**")
            if sf_tree.splits:
                st.html(f'<div class="tablewrap">{H.split_steps_table(sf_tree.splits, total)}</div>')
                st.caption(f"{len(sf_tree.splits)} divisions turn {len(counts)} symbols into "
                           f"{len(counts)} codewords. A group that appears in a later step is one of "
                           "the two halves of an earlier step; a group of one symbol is not divided "
                           "again. Each row gives the counts and the probabilities on both sides of "
                           "the cut.")
            else:
                st.caption("One symbol needs no division: its codeword is 0.")
            _summary(shannon_fano)
            st.caption(
                "Splitting at the closest totals is not the same rule as Huffman's merge of the two "
                "smallest totals, so the two codes can differ in length as well as in their "
                "codewords: L = "
                f"{shannon_fano.statistics.average_code_length:.4f} bits per symbol here and "
                f"{huffman.statistics.average_code_length:.4f} for Huffman. Both are prefix codes, "
                "so both decode without loss.")

    # 4. Huffman, only while it is the chosen algorithm
    if algorithm_key == "huffman":
        with st.container(key="text_huffman"):
            st.subheader("Huffman coding")
            st.caption(
                "Write the symbols in one column, most probable at the top. Merge the two smallest "
                "probabilities, write the merged total at the junction, and repeat until one node "
                "holds everything. The upper branch is 0 and the lower branch is 1, so each codeword "
                "is read back from the final 1 to its symbol. When two entries have the same "
                "probability the lower row is taken first, and a merged total is written above an "
                "entry of the same value; of two equal entries the one already in the column keeps "
                "the 0 branch.")
            if huffman_tree is None:
                st.caption("The message is empty, so there is no tree to draw.")
            else:
                st.markdown("**The column the merge starts from, most probable first**")
                st.html(H.huffman_column(counts, total))
                merges = huffman_merges(counts)
                limit = None if len(counts) <= 24 else 12
                st.markdown("**The merges, in order**")
                st.html(f'<div class="tablewrap">'
                        f'{H.huffman_merge_table(merges, leaf_count=len(counts), total=total, limit=limit)}</div>')
                st.caption(
                    "Each row merges the two entries at the bottom of the column, gives the "
                    "larger of the two the upper branch (0) and the smaller the lower branch (1), "
                    "and writes the new total above any entry that already holds the same "
                    "probability. The last column is the whole column as it stands after that "
                    "merge."
                    + ("" if limit is None else
                       f" Showing the first {limit} of {len(merges)} merges."))
                st.markdown("**The tree, with the branch bits**")
                leaves = sum(1 for _ in huffman_tree.leaves())
                row = 30 if leaves <= 16 else 22 if leaves <= 28 else 16
                st.html(H.huffman_tree_html(huffman_tree, counts, total, row=row))
                st.markdown("**The codewords read off the tree**")
                st.html(f'<div class="tablewrap">'
                        f'{H.huffman_code_table(huffman_tree, counts, total)}</div>')
                _summary(huffman)

    # 5. bit streams
    with st.container(key="text_bitstreams"):
        st.subheader("Encoded bit streams")
        fixed_bits = max(1, ceil(log2(len(counts)))) * len(original) if counts else 0
        bits = len(selected.encoded_bits)
        width = max(1, ceil(log2(len(counts)))) if counts else 1
        st.html(H.data_table(
            ["Code", "Bits", "Bits per symbol", f"Fixed {width}-bit bits", "Saving"],
            [[selected_name,
              str(bits),
              f"{bits / len(original):.4f}" if original else "—",
              str(fixed_bits),
              f"{100 * (1 - bits / fixed_bits):.2f}%" if fixed_bits else "—"]]))
        st.caption(f"The {selected_name} stream is the one Hamming encodes and the channel "
                   "carries.")
        st.markdown(f"**{selected_name} stream**")
        common.bit_summary(selected.encoded_bits, limit=240,
                           note=f"{len(selected.encoded_bits):,} bits · showing the first "
                                f"{min(len(selected.encoded_bits), 240)}.")

    # 6. Hamming encoding, before the channel
    with st.container(key="text_hamming_encode"):
        st.subheader("Hamming encoding, before the channel")
        common.hamming_encode_section(selected.encoded_bits, key_prefix="text",
                                      label=f"{selected_name} stream",
                                      mode=result.hamming_mode)

    # 7. channel
    with st.container(key="text_channel"):
        st.subheader("Channel")
        common.channel_section(result, key_prefix="text")

    # 8. Hamming decoding
    with st.container(key="text_hamming_decode"):
        st.subheader("Hamming decoding")
        common.hamming_decode_section(result, key_prefix="text")

    # 9. extended (8,4) code, only while the chain actually runs it
    if result.hamming_mode == "8,4":
        with st.container(key="text_hamming_84"):
            st.subheader("Hamming (8,4): the extra bit that detects two errors")
            common.extended_hamming_section(selected.encoded_bits, key_prefix="text",
                                            mode=result.hamming_mode)

    # 10. source decoding
    with st.container(key="text_source_decode"):
        st.subheader("Source decoding")
        corrected_text = result.coded.reception.output
        uncorrected_text = result.direct.reception.output
        st.caption(
            "The decoder holds the same table the encoder used and reads the received bits from "
            "left to right. It never looks ahead: it keeps taking bits until they match a "
            "codeword in the table, writes that symbol out, and starts again. That works because "
            "no codeword is the beginning of another one.")

        st.markdown(f"**The {selected_name} table the decoder works from, code first**")
        rows = sorted(((word, symbol, counts[symbol] / total)
                       for symbol, word in selected.codebook.items()),
                      key=lambda row: (len(row[0]), row[0]))
        st.html(f'<div class="tablewrap">{H.code_to_symbol_table(rows)}</div>')
        st.caption(f"The bits arriving from the Hamming decoder are read with this table, because "
                   f"it is the {selected_name} code the message was sent with. No other table is "
                   "shown, since only one code is carried.")

        st.markdown("**Recovered before correction**")
        if isinstance(uncorrected_text, str):
            changed = sum(1 for a, b in zip(original, uncorrected_text) if a != b)
            changed += abs(len(original) - len(uncorrected_text))
            st.caption(f"The same received bits, with the data positions read exactly as they "
                       f"arrived and no repair: {len(uncorrected_text):,} characters, "
                       f"{changed:,} of them different from the message.")
            st.html(H.text_panel(uncorrected_text, reference=original))
        else:
            st.caption("Without correction the received bits do not decode into text at all.")

        st.markdown("**Recovered after correction**")
        if isinstance(corrected_text, str):
            changed = sum(1 for a, b in zip(original, corrected_text) if a != b)
            changed += abs(len(original) - len(corrected_text))
            st.caption(f"After the Hamming decoder: {len(corrected_text):,} characters, "
                       f"{changed:,} of them different from the message.")
            st.html(H.text_panel(corrected_text, reference=original))
        else:
            st.caption("The corrected stream could not be decoded into text.")

        st.markdown("**Show steps**")
        show = st.toggle("Walk through the first codewords", key="text_show_steps",
                         help="Read the corrected bits one codeword at a time and show what the "
                              "table gave back for each one.")
        if show:
            bits = result.coded.reception.hamming.data_bits if result.coded.reception.hamming else ""
            steps = _decode_steps(bits, selected.codebook, limit=24)
            if not steps:
                st.caption("There is nothing to walk through: the corrected stream is empty.")
            else:
                st.html(f'<div class="tablewrap">{H.decode_steps_table(steps)}</div>')
                st.caption(f"The first {len(steps)} symbols of "
                           f"{len(corrected_text) if isinstance(corrected_text, str) else 0:,}. "
                           "Each row is one codeword: where it started in the corrected bit "
                           "stream, the bits read, the symbol the table gave for them, and the "
                           "text built up so far.")

    # 11. reconstruction
    with st.container(key="text_reconstruction"):
        st.subheader("Reconstruction")
        common.reconstruction_section(original, result, is_image=False, key_prefix="text")

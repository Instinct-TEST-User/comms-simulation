"""The text tab: source coding, the Hamming encoder, the channel and the decoders."""

from __future__ import annotations

from math import ceil, log2

import streamlit as st

from infotheory.hamming import encode_bits
from infotheory.prefix import build_huffman_tree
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

    # 3. Shannon-Fano
    with st.container(key="text_shannon_fano"):
        st.subheader("Shannon-Fano coding")
        st.caption(
            "Write the symbols in one column, most frequent first. Join the two smallest totals, "
            "write the merged total as a new row at the bottom, and repeat until one row holds "
            "everything. On a tie the row that comes first keeps its place, which decides both "
            "which two rows are joined and which of them takes the 0 branch. The code is then "
            "read off the merged tree: 0 for the upper branch and 1 for the lower. This is the "
            "method of the written solutions; the table below shows the code, and the merges are "
            "listed underneath it.")
        st.html(f'<div class="tablewrap">{H.shannon_fano_table(sf_tree, counts, total)}</div>')
        st.markdown("**The merges, in order**")
        if sf_tree.merges:
            st.html(f'<div class="tablewrap">{H.merge_steps_table(sf_tree.merges)}</div>')
            st.caption(f"{len(sf_tree.merges)} merges turn {len(counts)} symbols into one tree. "
                       "A row that appears in both a merge and a later merge is a total carried "
                       "down the column.")
        else:
            st.caption("One symbol needs no merge: its codeword is 0.")
        _summary(shannon_fano)
        st.caption(
            "Joining the two smallest totals each time is the same rule the Huffman encoder "
            "uses, so both codes reach the same average length: "
            f"L = {shannon_fano.statistics.average_code_length:.4f} bits per symbol here and "
            f"{huffman.statistics.average_code_length:.4f} for Huffman. The codewords themselves "
            "differ, because the two builders break ties in a different order.")

    # 4. Huffman
    with st.container(key="text_huffman"):
        st.subheader("Huffman coding")
        st.caption(
            "Merge the two smallest probabilities, write the merged total at the junction, and "
            "repeat until one node holds everything. The upper branch is 0 and the lower branch "
            "is 1, so each symbol's codeword is read from the root back to its leaf.")
        if huffman_tree is None:
            st.caption("The message is empty, so there is no tree to draw.")
        else:
            leaves = sum(1 for _ in huffman_tree.leaves())
            row = 30 if leaves <= 16 else 22 if leaves <= 28 else 16
            st.html(H.huffman_tree_html(huffman_tree, counts, total, row=row))
            st.html(f'<div class="tablewrap">'
                    f'{H.huffman_code_table(huffman_tree, counts, total)}</div>')
            _summary(huffman)

    # 5. bit streams
    with st.container(key="text_bitstreams"):
        st.subheader("Encoded bit streams")
        fixed_bits = max(1, ceil(log2(len(counts)))) * len(original) if counts else 0
        rows = []
        for name, encoding in (("Shannon-Fano", shannon_fano), ("Huffman", huffman)):
            bits = len(encoding.encoded_bits)
            rows.append({
                "Code": name,
                "Bits": bits,
                "Bits per symbol": f"{bits / len(original):.4f}" if original else "—",
                f"Fixed {max(1, ceil(log2(len(counts)))) if counts else 1}-bit bits": fixed_bits,
                "Saving": f"{100 * (1 - bits / fixed_bits):.2f}%" if fixed_bits else "—",
            })
        st.dataframe(rows, hide_index=True)
        st.caption(f"The {selected_name} stream is the one Hamming encodes and the channel "
                   "carries; the other is here for comparison.")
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

        st.markdown("**The table the decoder works from, code first**")
        table_columns = st.columns(2)
        for column, (name, encoding) in zip(table_columns,
                                            (("Shannon-Fano", shannon_fano), ("Huffman", huffman))):
            with column:
                st.markdown(f"**{name}**" + (" · the stream above"
                                             if name == selected_name else ""))
                rows = sorted(((word, symbol, counts[symbol] / total)
                               for symbol, word in encoding.codebook.items()),
                              key=lambda row: (len(row[0]), row[0]))
                st.html(f'<div class="tablewrap">{H.code_to_symbol_table(rows)}</div>')
        st.caption(f"The bits arriving from the Hamming decoder are read with the {selected_name} "
                   "table, because that is the code the message was sent with. The other table "
                   "belongs to the other algorithm and would not decode this stream.")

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
        common.reconstruction_section(original, result, is_image=False)

    # 12. deferred
    common.deferred_section(result, key_prefix="text")

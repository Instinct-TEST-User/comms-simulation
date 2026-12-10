"""Sections shared by the text and image tabs: channel, Hamming, reconstruction."""

from __future__ import annotations

from html import escape
from math import isinf

import numpy as np
import streamlit as st

from infotheory.hamming import (
    block_layout,
    block_width,
    decode_block,
    decode_block_extended,
    encode_bits,
    encode_block,
    encode_block_extended,
    flip_bits,
)
from views import html as H


def number(value, places: int = 4) -> str:
    """Format a measurement the way the dashboard prints it."""
    if value is None:
        return "Unavailable"
    if isinf(value):
        return "∞"
    text = f"{value:.{places}g}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text


TEXT_PREVIEW = 4096


def text_output(value: str, *, name: str, reference: str | None = None) -> None:
    """Show a recovered text, with the whole of it downloadable past the preview.

    Same behaviour as version 1.1: the panel shows the first 4,096 characters,
    says so, and offers the full text as a plain UTF-8 download.
    """
    st.html(H.text_panel(value, reference=reference, limit=TEXT_PREVIEW))
    if len(value) > TEXT_PREVIEW:
        st.caption(f"Showing the first {TEXT_PREVIEW:,} characters.")
        st.download_button("Download full text", value.encode("utf-8"),
                           file_name=f"{name}.txt", mime="text/plain",
                           key=f"download_{name}", on_click="ignore")


def metric_row(items) -> None:
    """A row of equal-width metric cards."""
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def bit_summary(bits: str, *, marked=(), limit: int = 240, note: str | None = None) -> None:
    """Show a bit window, with an optional caption."""
    st.html(H.bit_groups(bits, marked=marked, limit=limit))
    if note:
        st.caption(note)


# --------------------------------------------------------------------------- #
# Hamming encoding, before the channel
# --------------------------------------------------------------------------- #
def hamming_encode_section(bits: str, *, key_prefix: str, label: str = "source bits",
                           mode: str = "7,4") -> None:
    """Group the stream into 4-bit blocks and show the parity the encoder adds."""
    width = block_width(mode)
    encoding = encode_bits(bits, mode)
    blocks = (len(bits) + 3) // 4
    rate = "4/7 = 0.5714" if width == 7 else "1/2 = 0.5000"
    st.markdown(f"**Hamming ({mode}) encoding of the {label}**")
    st.caption(
        f"{len(bits):,} bits become {blocks:,} blocks of 4, each sent as {width} bits: "
        f"{len(encoding.encoded_bits):,} bits on the channel, a rate of {rate}. "
        + ("Each of the three overlapping circles must end with even parity, so three parity "
           "bits are added to every block."
           if width == 7 else
           "Each of the three overlapping circles must end with even parity, and one more bit "
           "makes the whole word even, so four parity bits are added to every block."))

    shown = min(blocks, 8)
    rows = []
    for index in range(shown):
        data = bits[4 * index:4 * index + 4].ljust(4, "0")
        if width == 7:
            codeword = encode_block(data)
            layout = block_layout(codeword)
            parity = layout.parity_bits
            rows.append([
                str(index + 1), (f'<span class="mono">{data}</span>', "code"),
                (f'<span class="mono">{parity["red"]} {parity["green"]} {parity["blue"]}</span>',
                 "code"),
                (f'<span class="mono">{codeword}</span>', "code"),
                ("even", "ok"), ("even", "ok"), ("even", "ok"),
            ])
        else:
            codeword = encode_block_extended(data)
            layout = block_layout(codeword[:7])
            parity = layout.parity_bits
            rows.append([
                str(index + 1), (f'<span class="mono">{data}</span>', "code"),
                (f'<span class="mono">{parity["red"]} {parity["green"]} {parity["blue"]} '
                 f'{codeword[7]}</span>', "code"),
                (f'<span class="mono">{codeword}</span>', "code"),
                ("even", "ok"), ("even", "ok"), ("even", "ok"), ("even", "ok"),
            ])
    headers = ["Block", "Data bits", "Added p1 p2 p4" + ("" if width == 7 else " p8"),
               "Code word", "Red", "Green", "Blue"] + ([] if width == 7 else ["Total"])
    st.html(H.data_table(headers, rows))
    if blocks > shown:
        st.caption(f"Showing the first {shown} of {blocks:,} blocks.")

    st.markdown("**The seven bits in their three circles**")
    choices = [f"Block {index + 1} · {bits[4 * index:4 * index + 4].ljust(4, '0')}"
               for index in range(min(blocks, 40))]
    chosen = st.selectbox("Circle diagram for", choices, key=f"{key_prefix}_encode_block",
                          label_visibility="collapsed")
    position = choices.index(chosen)
    data = bits[4 * position:4 * position + 4].ljust(4, "0")
    codeword = encode_block(data) if width == 7 else encode_block_extended(data)
    st.html(H.hamming_venn_html(
        block_layout(codeword[:7]),
        title=f"Block {position + 1} · data {data} · code word {codeword}"))
    st.caption(
        "Each circle carries four bits and must be even. Four regions hold the data bits "
        "(d1 to d4) and three hold the parity bits the encoder added (p1, p2, p4)."
        + ("" if width == 7 else f" The eighth bit, {codeword[7]}, sits outside the circles: it "
           "covers the whole word."))

    st.markdown("**The encoded stream that enters the channel**")
    bit_summary(encoding.encoded_bits, limit=168,
                note=f"{len(encoding.encoded_bits):,} bits · showing the first "
                     f"{min(len(encoding.encoded_bits), 168)} · groups of eight are separated "
                     "only for reading, the channel sends one bit after another.")


# --------------------------------------------------------------------------- #
# channel
# --------------------------------------------------------------------------- #
def channel_section(result, *, key_prefix: str) -> None:
    """The AWGN channel: symbols in, noise added, hard decisions out."""
    wave = result.coded.channel
    st.caption(
        f"Eb/N0 {result.eb_n0_db:g} dB · seed {result.seed if result.seed is not None else 'not used'} · "
        f"noise σ {number(wave.noise_stddev)} · mode {wave.noise_mode.replace('_', ' ')}. "
        "Bit 1 is sent as +1 and bit 0 as −1, Gaussian noise is added, and the receiver "
        "decides 1 when the sample is above zero.")
    metric_row((
        ("Transmitted bits", f"{wave.transmitted_bit_count:,}"),
        ("Channel errors", f"{wave.error_count:,}"),
        ("Measured BER", number(wave.ber)),
    ))

    samples = len(wave.noisy_symbols)
    if samples:
        rows = []
        for index in range(min(samples, 10)):
            sent = "1" if wave.transmitted_symbols[index] > 0 else "0"
            received = wave.received_bits[index] if index < len(wave.received_bits) else "?"
            wrong = sent != received
            rows.append([
                str(index + 1), sent,
                (f"{wave.transmitted_symbols[index]:+.3f}", "code"),
                (f"{wave.noise_samples[index]:+.3f}", "code"),
                (f"{wave.noisy_symbols[index]:+.3f}", "code"),
                (received, "bad" if wrong else "ok"),
            ])
        st.markdown("**First samples through the channel**")
        st.html(H.data_table(
            ["Bit", "Sent", "Symbol x", "Noise n", "Received y = x + n", "Decision"], rows))
        st.caption(f"{samples:,} of {wave.transmitted_bit_count:,} samples were kept for "
                   "inspection; the decision is 1 when y > 0.")

    st.markdown("**Received bits**")
    bit_summary(wave.received_bits, marked=wave.error_positions, limit=240,
                note=f"{wave.error_count:,} of {wave.transmitted_bit_count:,} bits flipped · "
                     "red marks a flipped bit · showing the first "
                     f"{min(wave.transmitted_bit_count, 240)} bits.")


# --------------------------------------------------------------------------- #
# Hamming decoding
# --------------------------------------------------------------------------- #
def _block_rows(transmitted: str, received: str, *, wanted: int = 10, mode: str = "7,4"):
    """Pair each received block with what was sent and what the receiver concluded."""
    width = block_width(mode)
    count = min(len(transmitted), len(received)) // width
    rows, shown = [], 0
    for index in range(count):
        sent = transmitted[width * index:width * index + width]
        got = received[width * index:width * index + width]
        layout = block_layout(got[:7])
        extended = decode_block_extended(got) if width == 8 else None
        flagged = extended.error_detected if extended is not None else bool(layout.odd_circles)
        if not flagged:
            continue
        decoded = decode_block(got[:7]) if width == 7 else None
        rows.append([index, sent, got, layout, layout.flagged_region, decoded, extended])
        shown += 1
        if shown >= wanted:
            break
    return rows


def hamming_decode_section(result, *, key_prefix: str) -> None:
    """Recompute the circle parities on the received stream and correct one bit."""
    mode = result.hamming_mode
    width = block_width(mode)
    source_bits = (result.source.encoded_bits if hasattr(result.source, "encoded_bits")
                   else result.source.payload_bits)
    transmitted = encode_bits(source_bits, mode).encoded_bits
    received = result.coded.channel.received_bits
    hamming = result.coded.reception.hamming
    corrected = hamming.data_bits if hamming is not None else ""
    correction = result.correction

    st.caption(
        "The receiver recomputes the parity of each circle. All three even means no error; "
        "otherwise the set of odd circles names the region, and the bit in that region is "
        "flipped. "
        + ("A (7,4) code corrects one error per block."
           if width == 7 else
           "An (8,4) code corrects one error per block and, because the total parity then "
           "stays even, proves a two-error block instead of flipping a third bit."))
    metric_row((
        ("Data errors before", f"{correction.data_errors_before:,}"),
        ("Corrected data bits", f"{correction.corrected_data_bits:,}"),
        ("Remaining data errors", f"{correction.remaining_data_errors:,}"),
        ("New data errors", f"{correction.newly_introduced_data_errors:,}"),
    ))

    rows = _block_rows(transmitted, received, mode=mode)
    st.markdown("**Blocks whose circles disagree**")
    if not rows:
        st.caption("Every circle in every block came out even, so the receiver saw no error.")
    else:
        table = []
        for index, sent, got, layout, flagged, decoded, extended in rows:
            cells = [
                str(index + 1),
                (f'<span class="mono">{got}</span>', "code"),
                ("ERROR" if layout.parities["red"] else "OK",
                 "bad" if layout.parities["red"] else "ok"),
                ("ERROR" if layout.parities["green"] else "OK",
                 "bad" if layout.parities["green"] else "ok"),
                ("ERROR" if layout.parities["blue"] else "OK",
                 "bad" if layout.parities["blue"] else "ok"),
            ]
            if width == 8:
                cells.append(("odd" if extended.overall_parity else "even",
                              "bad" if extended.overall_parity else "ok"))
                cells.append((extended.verdict_text,
                              "bad" if extended.verdict == "double" else "ok"))
                cells.append((f'<span class="mono">{extended.corrected_codeword}</span>', "code"))
                cells.append((f'<span class="mono">{extended.data_bits}</span>', "code"))
                cells.append(("yes", "ok") if extended.corrected_codeword == sent else ("no", "bad"))
            else:
                cells.append(flagged.key.replace("-", " + ") if flagged else "none")
                cells.append((f'<span class="mono">{decoded.corrected_codeword}</span>', "code"))
                cells.append((f'<span class="mono">{decoded.data_bits}</span>', "code"))
                cells.append(("yes", "ok") if decoded.corrected_codeword == sent else ("no", "bad"))
            table.append(cells)
        headers = (["Block", "Received", "Red", "Green", "Blue", "Total", "Verdict",
                    "Word after decoding", "Data bits", "Matches sent"]
                   if width == 8 else
                   ["Block", "Received", "Red", "Green", "Blue", "Region flagged",
                    "Corrected word", "Data bits", "Matches sent"])
        st.html(H.data_table(headers, table))
        st.caption(f"Showing {len(rows)} of {len(received) // width:,} blocks.")

        first = rows[0]
        st.markdown("**The first flagged block, in its circles**")
        st.html(H.hamming_venn_html(
            first[3], title=f"Block {first[0] + 1} as received · {first[2][:7]}"
                            + ("" if width == 7 else f" · overall bit {first[2][7]}")))
        st.caption("The odd circles point at one region. "
                   + ("That bit is flipped, and the four data bits are read back out."
                      if width == 7 else
                      "With odd total parity that bit is flipped; with even total parity the "
                      "block is reported instead of repaired."))

    st.markdown("**Corrected bit stream**")
    differences = tuple(index for index, (a, b) in enumerate(zip(source_bits, corrected)) if a != b)
    bit_summary(corrected, marked=differences, limit=240,
                note=f"{len(corrected):,} data bits after correction · "
                     f"{len(differences):,} differ from what the sender encoded · "
                     f"showing the first {min(len(corrected), 240)}.")


# --------------------------------------------------------------------------- #
# extended (8,4) code
# --------------------------------------------------------------------------- #
def extended_hamming_section(bits: str, *, key_prefix: str, mode: str = "7,4") -> None:
    """The (8,4) code: one overall parity bit separates one error from two."""
    st.caption(
        "The (7,4) decoder above flips the bit its circles name, so it repairs one error per "
        "block. It cannot tell a one-error block from a two-error block: two errors leave the "
        "circles pointing at a third bit, the decoder flips that bit, and it reports success "
        "while the data is wrong. One overall parity bit over the whole word separates the two "
        "cases. The lectures cover only (7,4); this section follows the standard definition of "
        f"the extended code. The chain above is set to ({mode}) right now, so the numbers it "
        "reports are the ones this section describes.")
    blocks = (len(bits) + 3) // 4
    if blocks == 0:
        st.caption("There are no data bits to encode.")
        return
    choices = [f"Block {index + 1} · {bits[4 * index:4 * index + 4].ljust(4, '0')}"
               for index in range(min(blocks, 40))]
    chosen = st.selectbox("Block for the (8,4) demonstration", choices,
                          key=f"{key_prefix}_extended_block", label_visibility="collapsed")
    position = choices.index(chosen)
    data = bits[4 * position:4 * position + 4].ljust(4, "0")
    seven = encode_block(data)
    eight = encode_block_extended(data)

    st.html(H.data_table(
        ["Data bits", "Seven-bit (7,4) word", "Overall parity bit", "Eight-bit (8,4) word"],
        [[(f'<span class="mono">{data}</span>', "code"),
          (f'<span class="mono">{seven}</span>', "code"),
          (f'<span class="mono">{eight[7]}</span>', "code"),
          (f'<span class="mono">{eight}</span>', "code")]]))
    st.caption("The eighth bit is 0 when the seven-bit word already holds an even number of ones "
               "and 1 when it does not, so every (8,4) word has even parity.")

    st.markdown("**What the receiver concludes**")
    cases = (
        ("No error", eight),
        ("One error, position 3", flip_bits(eight, (3,))),
        ("Two errors, positions 3 and 5", flip_bits(eight, (3, 5))),
        ("Only the overall parity bit", flip_bits(eight, (8,))),
    )
    rows = []
    for label, received in cases:
        diagnostic = decode_block_extended(received)
        rows.append([
            label,
            (f'<span class="mono">{received}</span>', "code"),
            str(diagnostic.syndrome),
            "even" if diagnostic.overall_parity == 0 else "odd",
            (diagnostic.verdict_text, "bad" if diagnostic.verdict == "double" else "ok"),
            (f'<span class="mono">{diagnostic.data_bits}</span>', "code"),
        ])
    st.html(H.data_table(
        ["Case", "Received word", "Syndrome", "Total parity", "Verdict", "Data out"], rows))
    st.caption("A nonzero syndrome with odd total parity is one error. A nonzero syndrome with "
               "even total parity cannot be one error, so it is reported and left alone. Two "
               "errors never flip a bit here.")

    st.markdown("**The two-error case, in full**")
    received = flip_bits(eight, (3, 5))
    seven_receiver = decode_block(received[:7])
    extended = decode_block_extended(received)
    st.html(H.data_table(
        ["", "Sent word", "Received word"],
        [["Bits", (f'<span class="mono">{eight}</span>', "code"),
          (f'<span class="mono">{received}</span>', "code")]]))
    left, right = st.columns(2)
    with left:
        st.markdown("**(7,4) receiver**")
        for label, value in (
            ("Syndrome", str(seven_receiver.syndrome)),
            ("Position it flips", str(seven_receiver.corrected_bit_position)),
            ("Data it outputs", seven_receiver.data_bits),
        ):
            st.markdown(f"{label}: **{value}**")
        st.caption(f"It reports a repaired block and outputs {seven_receiver.data_bits}, but the "
                   f"sender put {data} on the channel. The error was never detected, so the "
                   "damage reaches the source decoder.")
    with right:
        st.markdown("**(8,4) receiver**")
        for label, value in (
            ("Syndrome", str(extended.syndrome)),
            ("Total parity", "even" if extended.overall_parity == 0 else "odd"),
            ("Verdict", extended.verdict_text),
        ):
            st.markdown(f"{label}: **{value}**")
        st.caption("The syndrome alone would point at position "
                   f"{extended.syndrome}, exactly as the (7,4) receiver did. The even total "
                   "parity says two bits changed, so the block is flagged as detected and not "
                   "corrected, and the receiver asks for it again instead of passing wrong data "
                   "on.")


# --------------------------------------------------------------------------- #
# source decoding and reconstruction
# --------------------------------------------------------------------------- #
def reconstruction_section(original, result, *, is_image: bool) -> None:
    """The three outputs side by side: original, uncorrected, corrected."""
    panels = (
        ("Original", original),
        ("Corrupted output - direct decoding, no correction", result.direct.reception.output),
        ("Corrected output - Hamming decoder", result.coded.reception.output),
    )
    with st.container(key="recon_titles"):
        for column, (title, _value) in zip(st.columns(3), panels):
            column.markdown(f"**{title}**")
    with st.container(key="recon_bodies"):
        for index, (column, (title, value)) in enumerate(zip(st.columns(3), panels)):
            with column:
                if index and value is None:
                    st.caption("No readable output at this noise level.")
                elif isinstance(value, np.ndarray):
                    H.zoomable(value, width=320)
                elif value == "":
                    st.caption("Empty text")
                else:
                    text_output(value, name=("original", "direct", "corrected")[index],
                                reference=original if index == 0 else None)


def deferred_section(result, *, key_prefix: str) -> None:
    """The comparisons kept to the end of the page: uncoded path and diagnostics."""
    st.subheader("Deferred comparisons and diagnostics")
    st.caption("These are not part of the chain above. They compare the two receivers and "
               "keep the raw waveform and position lists for inspection.")
    st.html(H.data_table(
        ["Path", "Rate", "Transmitted bits", "Channel errors", "Channel BER",
         "Data errors after reception", "Data BER"],
        [[(name, ""),
          (f"{branch.channel.rate:.4g}", "num"),
          (f"{branch.channel.transmitted_bit_count:,}", "num"),
          (f"{branch.channel.error_count:,}", "num"),
          (number(branch.channel.ber), "num"),
          (f"{branch.frame_bit_errors:,}", "num"),
          (number(branch.frame_ber), "num")]
         for name, branch in (("Direct / Uncoded", result.direct), ("Hamming Coded", result.coded))]))
    st.caption("Both receivers read the same received bits, so the channel columns match; the "
               "last two columns show what each one ends up with.")

    correction = result.correction
    st.markdown(f"**Hamming correction · {correction.status}**")
    detail = f"Parity bit errors: {correction.parity_bit_errors:,}."
    if correction.detected_uncorrectable_blocks:
        detail += (f" {correction.detected_uncorrectable_blocks:,} blocks were proved to hold "
                   "two errors and were left uncorrected.")
    st.caption(detail)

    with st.expander("AWGN · waveform and bit errors"):
        wave = result.coded.channel
        count = len(wave.noisy_symbols)
        st.caption(f"Noise σ {number(wave.noise_stddev)} · raw BER {number(wave.ber)} · "
                   f"{count:,} of {wave.transmitted_bit_count:,} waveform samples retained.")
        if count:
            st.line_chart({"Transmitted": wave.transmitted_symbols, "Noise": wave.noise_samples,
                           "Received": wave.noisy_symbols, "Decision threshold": np.zeros(count)},
                          x_label="Transmitted bit index", y_label="Amplitude", height=220)
        _positions("Raw channel errors (transmitted indices)", wave.error_positions,
                   wave.error_count, result.coded.raw_error_positions_truncated)
        _positions("Remaining data errors (logical indices)",
                   correction.remaining_data_error_positions, correction.remaining_data_errors,
                   correction.remaining_positions_truncated)
        _positions("New data errors (logical indices)",
                   correction.newly_introduced_data_error_positions,
                   correction.newly_introduced_data_errors,
                   correction.newly_introduced_positions_truncated)
        _positions("Parity errors (transmitted indices)", correction.parity_error_positions,
                   correction.parity_bit_errors, correction.parity_positions_truncated)


def _positions(label: str, positions, total: int, truncated: bool) -> None:
    summary = f"{label} · {total:,} total"
    if truncated:
        summary += f" · showing {len(positions):,} (truncated)"
    st.markdown(f"**{summary}**")
    if positions:
        st.code(", ".join(map(str, positions)), language=None)

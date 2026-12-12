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


def text_output(value: str, *, name: str, reference: str | None = None,
                key: str | None = None) -> None:
    """Show a recovered text, with the whole of it downloadable past the preview.

    Same behaviour as version 1.1: the panel shows the first 4,096 characters,
    says so, and offers the full text as a plain UTF-8 download.
    """
    st.html(H.text_panel(value, reference=reference, limit=TEXT_PREVIEW))
    if len(value) > TEXT_PREVIEW:
        st.caption(f"Showing the first {TEXT_PREVIEW:,} characters.")
        st.download_button("Download full text", value.encode("utf-8"),
                           file_name=f"{name}.txt", mime="text/plain",
                           key=key or f"download_{name}", on_click="ignore")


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

    st.markdown("**The bits in their three circles**")
    choices = [f"Block {index + 1} · {bits[4 * index:4 * index + 4].ljust(4, '0')}"
               for index in range(min(blocks, 40))]
    chosen = st.selectbox("Circle diagram for", choices, key=f"{key_prefix}_encode_block",
                          label_visibility="collapsed")
    position = choices.index(chosen)
    data = bits[4 * position:4 * position + 4].ljust(4, "0")
    codeword = encode_block(data) if width == 7 else encode_block_extended(data)
    st.html(H.hamming_venn_html(
        block_layout(codeword[:7]), codeword=codeword, parity_only=True,
        overall=(int(codeword[7]) if width == 8 else None),
        title=f"Block {position + 1} · data {data} · code word {codeword}"))
    st.caption(
        "Each circle carries four bits and must be even. Four regions hold the data bits "
        "(d1 to d4) and three hold the parity bits the encoder added (p1, p2, p4)."
        + ("" if width == 7 else f" The eighth bit, {codeword[7]}, sits outside the circles: it "
           "covers the whole word."))

    st.markdown("**The encoded stream that enters the channel**")
    bit_summary(encoding.encoded_bits, limit=240,
                note=f"{len(encoding.encoded_bits):,} bits · showing the first "
                     f"{min(len(encoding.encoded_bits), 240)} · groups of eight are separated "
                     "only for reading, the channel sends one bit after another.")


# --------------------------------------------------------------------------- #
# channel
# --------------------------------------------------------------------------- #
def source_bits_of(result) -> str:
    """The bits the source coder produced, before the Hamming encoder."""
    return (result.source.encoded_bits if hasattr(result.source, "encoded_bits")
            else result.source.payload_bits)


def channel_input_bits(result) -> str:
    """The stream the Hamming encoder hands to the channel."""
    return encode_bits(source_bits_of(result), result.hamming_mode).encoded_bits


def channel_section(result, *, key_prefix: str) -> None:
    """The AWGN channel: the bits going in, the noise, and the bits coming out."""
    wave = result.coded.channel
    seed = result.seed if result.seed is not None else "not used"
    st.caption(
        f"Eb/N0 {result.eb_n0_db:g} dB · seed {seed} · noise σ {number(wave.noise_stddev)} · "
        f"mode {wave.noise_mode.replace('_', ' ')}. Bit 0 is sent as +1 and bit 1 as −1, the "
        "Gaussian noise is added to each symbol, and the receiver decides 0 when the sample is "
        "at or above zero and 1 when it is below.")
    metric_row((
        ("Transmitted bits", f"{wave.transmitted_bit_count:,}"),
        ("Channel errors", f"{wave.error_count:,}"),
        ("Measured BER", number(wave.ber)),
    ))

    entering = channel_input_bits(result)
    st.markdown("**Bits entering the channel**")
    bit_summary(entering, limit=240,
                note=f"{len(entering):,} bits, the Hamming-encoded stream · showing the first "
                     f"{min(len(entering), 240)} · every bit becomes one symbol: 0 goes out as "
                     "+1 and 1 goes out as −1.")

    st.markdown("**The noise added**")
    kept = len(wave.noisy_symbols)
    if kept:
        st.line_chart({"Sent symbol x": wave.transmitted_symbols,
                       "Noise sample n": wave.noise_samples,
                       "Received y = x + n": wave.noisy_symbols,
                       "Decision threshold": np.zeros(kept)},
                      x_label="Symbol index", y_label="Amplitude", height=250,
                      color=["#2E9E5B", "#83C9FF", "#FF2B2B", "#0068C9"])
        st.caption(f"One noise sample is drawn from a Gaussian of standard deviation σ "
                   f"{number(wave.noise_stddev)} for every symbol and added to it. A symbol that "
                   "crosses the zero line is decided as the other bit, which is what a channel "
                   f"error is. {kept:,} of {wave.transmitted_bit_count:,} samples were kept for "
                   "the drawing.")
    else:
        st.caption("No waveform samples were kept at this diagnostic limit, so there is nothing "
                   "to draw. Raise the diagnostic storage limit to see the noise.")

    if kept:
        rows = []
        for index in range(min(kept, 16)):
            sent = "0" if wave.transmitted_symbols[index] > 0 else "1"
            received = wave.received_bits[index] if index < len(wave.received_bits) else "?"
            wrong = sent != received
            rows.append([
                str(index + 1), (sent, "code"),
                (f"{wave.transmitted_symbols[index]:+.3f}", "code"),
                (f"{wave.noise_samples[index]:+.3f}", "code"),
                (f"{wave.noisy_symbols[index]:+.3f}", "code"),
                (received, "bad" if wrong else "ok"),
                ("flipped", "bad") if wrong else ("same", "ok"),
            ])
        st.markdown("**First samples through the channel**")
        st.html(H.data_table(
            ["Symbol", "Bit sent", "Symbol x", "Noise n", "Received y = x + n", "Bit decided",
             "Outcome"], rows))
        st.caption("Bit 0 is the symbol +1 and bit 1 is the symbol −1, so the sent bit is read "
                   "from the sign of x. The decision is 0 when y is at or above zero and 1 when it "
                   "is below, so a received symbol that crosses zero changes the bit.")

    st.markdown("**Bits leaving the channel**")
    bit_summary(wave.received_bits, marked=wave.error_positions, limit=240,
                note=f"{wave.error_count:,} of {wave.transmitted_bit_count:,} bits flipped · "
                     "red marks a flipped bit · showing the first "
                     f"{min(wave.transmitted_bit_count, 240)} bits. These are the bits the two "
                     "receivers work from.")


# --------------------------------------------------------------------------- #
# Hamming decoding
# --------------------------------------------------------------------------- #
# How many disagreeing blocks the receiver section lists before it stops.
FLAGGED_BLOCKS_SHOWN = 30


def _flagged_block_count(transmitted: str, received: str, *, mode: str = "7,4") -> int:
    """How many received blocks the receiver flags, over the whole stream."""
    width = block_width(mode)
    count = min(len(transmitted), len(received)) // width
    total = 0
    for index in range(count):
        got = received[width * index:width * index + width]
        if width == 8:
            total += bool(decode_block_extended(got).error_detected)
        else:
            total += bool(block_layout(got[:7]).odd_circles)
    return total


def _block_rows(transmitted: str, received: str, *, wanted: int | None = None, mode: str = "7,4"):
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
        if wanted is not None and shown >= wanted:
            break
    return rows


def block_number_list(numbers, *, total: int | None = None) -> str:
    """Block numbers as a compact list, with runs written as ranges."""
    ordered = list(numbers)
    if not ordered:
        return "none"
    parts, start, previous = [], ordered[0], ordered[0]
    for number in ordered[1:] + [None]:
        if number is not None and number == previous + 1:
            previous = number
            continue
        parts.append(str(start) if start == previous else f"{start}-{previous}")
        if number is not None:
            start = previous = number
    text = ", ".join(parts)
    return text + " …" if total is not None and total > len(ordered) else text


def _first_flagged_block(hamming) -> int:
    """The first block the receiver flagged, or zero when every retained block was clean."""
    for index, block in enumerate(hamming.blocks if hamming is not None else ()):
        if block.error_indicated or block.detected_uncorrectable:
            return index
    return 0


def hamming_decode_section(result, *, key_prefix: str) -> None:
    """Explain the decoder, then take one block and show the whole correction."""
    mode = result.hamming_mode
    width = block_width(mode)
    transmitted = channel_input_bits(result)
    received = result.coded.channel.received_bits
    hamming = result.coded.reception.hamming
    corrected = hamming.data_bits if hamming is not None else ""
    correction = result.correction
    extended = width == 8

    st.caption(
        "The receiver recomputes the parity of each circle of the received block. All three "
        "circles even means the block is a valid code word and nothing is changed. Otherwise the "
        "set of odd circles names one region, and the bit in that region is flipped before the "
        "four data bits are read out. The circles are the same three the encoder used, so the "
        "receiver needs nothing extra: the error position is written into the pattern of parities.")
    st.markdown("**What the receiver does with one block**")
    st.caption(
        "1. Read the seven bits into the three circles. 2. XOR the four bits of each circle; an "
        "odd result is that circle's syndrome bit. 3. The three syndrome bits, read as a binary "
        "number, give the one-based position of the suspected bit, and zero means no error. 4. "
        "Flip the suspected bit. 5. Take positions 3, 5, 6 and 7 as the four data bits."
        + ("" if not extended else
           " 6. With (8,4) the eighth bit is checked as well: a nonzero syndrome with odd total "
           "parity is one error and is corrected, and a nonzero syndrome with even total parity "
           "cannot be one error, so the block is reported as more than one error and left alone."))

    channel = result.coded.channel
    metric_row((
        ("Total channel errors", f"{channel.error_count:,}"),
        ("Data bits corrected", f"{correction.corrected_data_bits:,}"),
        ("Data errors still wrong", f"{correction.remaining_data_errors:,}"),
        ("Data bits made worse", f"{correction.newly_introduced_data_errors:,}"),
    ))
    st.caption(
        f"{channel.error_count:,} channel errors = {correction.data_errors_before:,} on data bits "
        f"+ {correction.parity_bit_errors:,} on parity bits. Of the data bits that arrived wrong, "
        f"{correction.corrected_data_bits:,} were corrected and "
        f"{correction.newly_introduced_data_errors:,} were made worse, so "
        f"{correction.remaining_data_errors:,} are still wrong: "
        f"{correction.data_errors_before:,} − {correction.corrected_data_bits:,} + "
        f"{correction.newly_introduced_data_errors:,} = {correction.remaining_data_errors:,}. "
        "A bit made worse is one the channel left right and the decoder flipped. "
        + ("With (8,4) a block that carries two errors is proved and left alone, so this count "
           "stays zero unless a block holds three errors or more."
           if extended else
           "(7,4) cannot tell one error from two, so a block with two errors sends the decoder "
           "to a third bit, and that flip is what makes a right bit wrong."))

    st.markdown("**Blocks by how many channel errors they carried**")
    st.caption("This is the sender's own count of what the channel did to each code word, so it "
               "shows what the code had to deal with, not only what it noticed.")
    rows = [[("One error in the block", ""),
             (f"{block_number_list(correction.one_error_block_numbers, total=correction.blocks_with_one_error)}"
              f" · {correction.blocks_with_one_error:,} blocks", "num"),
             ("correctable", "ok")],
            [("More than one error in the block", ""),
             (f"{block_number_list(correction.multiple_error_block_numbers, total=correction.blocks_with_multiple_errors)}"
              f" · {correction.blocks_with_multiple_errors:,} blocks", "num"),
             ("detected and left uncorrected" if extended else "not detectable, so it miscorrects",
              "bad")]]
    if extended:
        rows.append([("Of those, proved and left alone", ""),
                     (f"{correction.detected_uncorrectable_blocks:,}", "num"),
                     ("more than one error detected", "ok")])
    st.html(H.data_table(["Kind of block", "Blocks", "What the code does"], rows))
    st.caption(
        "A block with one error is repaired by both codes. A block with more than one error is "
        "where they differ: (7,4) cannot tell two errors from one, so it flips a third bit and "
        "passes wrong data on, while (8,4) proves the block holds more than one error and asks "
        "for it again instead of repairing it."
        if extended else
        "A block with one error is repaired. A block with more than one error is not: the circles "
        "point at some third bit, the decoder flips it, and the data it outputs is wrong even "
        "though it reports a successful repair. Choose (8,4) above to see the code that can tell "
        "the two cases apart.")

    total_blocks = len(received) // width
    if not total_blocks:
        st.caption("There are no complete blocks to decode.")
        return
    default = _first_flagged_block(hamming)
    st.markdown("**One block at a time**")
    chosen = st.selectbox(
        "Block", options=list(range(total_blocks)), index=min(default, total_blocks - 1),
        format_func=lambda index: f"Block {index + 1}", key=f"{key_prefix}_decode_block",
        help="Pick a block to see its circles, the bit the receiver flips, and what it read out.")
    start = chosen * width
    sent_word = transmitted[start:start + width]
    got_word = received[start:start + width]
    layout = block_layout(got_word[:7])
    diagnostic = decode_block_extended(got_word) if extended else None
    seven = decode_block(got_word[:7])
    flipped = diagnostic.corrected_position if extended else seven.corrected_bit_position
    data_out = diagnostic.data_bits if extended else seven.data_bits
    data_sent = sent_word[2] + sent_word[4:7]
    channel_errors = sum(1 for a, b in zip(sent_word, got_word) if a != b)

    st.html(H.hamming_venn_html(
        layout, title=f"Block {chosen + 1} as received · {got_word}", codeword=got_word,
        flipped=flipped, overall=(got_word[7] if extended else None)))
    metric_row((
        ("Sent word", sent_word),
        ("Received word", got_word),
        ("Syndrome", str(seven.syndrome)),
        ("Bit flipped", str(flipped) if flipped else "none"),
    ))
    if channel_errors == 0:
        st.caption("The channel left this block untouched, so every circle is even and the "
                   "receiver changes nothing.")
    elif extended and diagnostic.verdict == "double":
        st.caption(
            f"The channel changed {channel_errors} bits of this block. The syndrome points at "
            f"bit {seven.syndrome}, but the total parity is even, which one error can never "
            "produce, so the receiver reports more than one error detected and corrects nothing.")
    else:
        right = flipped is not None and sent_word[flipped - 1] != got_word[flipped - 1]
        st.caption(
            f"The channel changed {channel_errors} bit{'' if channel_errors == 1 else 's'} of "
            f"this block. The three parity checks give syndrome {seven.syndrome}, which names bit "
            f"{flipped}, and that bit is flipped back. Here the bit the receiver flipped "
            + ("was one of the bits the channel changed, so the repair is right. "
               if right else
               "was not one of the bits the channel changed, so the repair is wrong. ")
            + f"The data it reads out is {data_out} and the sender's data was {data_sent}.")

    flagged_rows = _block_rows(transmitted, received, wanted=FLAGGED_BLOCKS_SHOWN, mode=mode)
    if flagged_rows:
        flagged_total = _flagged_block_count(transmitted, received, mode=mode)
        st.markdown("**The first blocks whose circles disagree**")
        table = []
        for index, sent, got, block, flagged, decoded, ext in flagged_rows:
            cells = [str(index + 1), (f'<span class="mono">{got}</span>', "code")]
            cells += [("ERROR" if block.parities[circle] else "OK",
                       "bad" if block.parities[circle] else "ok")
                      for circle in ("red", "green", "blue")]
            if extended:
                cells.append(("odd" if ext.overall_parity else "even",
                              "bad" if ext.overall_parity else "ok"))
                cells.append((ext.verdict_text, "bad" if ext.verdict == "double" else "ok"))
                cells.append((f'<span class="mono">{ext.corrected_codeword}</span>', "code"))
                cells.append((f'<span class="mono">{ext.data_bits}</span>', "code"))
                cells.append(("yes", "ok") if ext.corrected_codeword == sent else ("no", "bad"))
            else:
                cells.append(flagged.key.replace("-", " + ") if flagged else "none")
                cells.append((f'<span class="mono">{decoded.corrected_codeword}</span>', "code"))
                cells.append((f'<span class="mono">{decoded.data_bits}</span>', "code"))
                cells.append(("yes", "ok") if decoded.corrected_codeword == sent else ("no", "bad"))
            table.append(cells)
        headers = (["Block", "Received", "Red", "Green", "Blue", "Total parity", "Verdict",
                    "Word after decoding", "Data bits", "Matches sent"]
                   if extended else
                   ["Block", "Received", "Red", "Green", "Blue", "Region named",
                    "Corrected word", "Data bits", "Matches sent"])
        st.html(H.data_table(headers, table))
        st.caption(
            f"All {flagged_total:,} blocks whose circles disagree are listed."
            if len(flagged_rows) >= flagged_total else
            f"Showing the first {len(flagged_rows):,} of {flagged_total:,} blocks whose circles "
            "disagree.")

    st.markdown("**Corrected bit stream**")
    sender = source_bits_of(result)
    differences = tuple(index for index, (a, b) in enumerate(zip(sender, corrected)) if a != b)
    bit_summary(corrected, marked=differences, limit=None,
                note=f"{len(corrected):,} data bits after correction · "
                     f"{len(differences):,} differ from what the sender encoded. "
                     "These bits go to the source decoder.")

    st.markdown(f"**Hamming correction · {correction.status}**")
    detail = (f"{channel.error_count:,} channel errors: {correction.corrected_data_bits:,} data "
              f"bits corrected, {correction.newly_introduced_data_errors:,} made worse, "
              f"{correction.remaining_data_errors:,} still wrong.")
    if correction.detected_uncorrectable_blocks:
        detail += (f" {correction.detected_uncorrectable_blocks:,} blocks were proved to hold "
                   "more than one error and were left uncorrected.")
    st.caption(detail)


# --------------------------------------------------------------------------- #
# extended (8,4) code
# --------------------------------------------------------------------------- #
def extended_hamming_section(bits: str, *, key_prefix: str, mode: str = "8,4") -> None:
    """The (8,4) code: one overall parity bit separates one error from two."""
    st.caption(
        "The (7,4) decoder flips the bit its circles name, so it repairs one error per block. It "
        "cannot tell a one-error block from a two-error block: two errors leave the circles "
        "pointing at a third bit, the decoder flips that bit, and it reports success while the "
        "data is wrong. One overall parity bit over the whole word separates the two cases. The "
        "lectures cover only (7,4); this section follows the standard definition of the extended "
        f"code. The chain above is set to ({mode}) right now, so the numbers it reports are the "
        "ones this section describes.")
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
                   "parity says two bits changed, so the block is flagged as more than one error "
                   "and left uncorrected: the receiver asks for it again instead of passing wrong "
                   "data on.")


# --------------------------------------------------------------------------- #
# source decoding and reconstruction
# --------------------------------------------------------------------------- #
def reconstruction_section(original, result, *, is_image: bool, key_prefix: str) -> None:
    """The three outputs side by side: original, uncorrected, corrected."""
    panels = (
        ("Original", original),
        ("Corrupted output - direct decoding, no correction", result.direct.reception.output),
        ("Corrected output - Hamming decoder", result.coded.reception.output),
    )
    with st.container(key=f"recon_titles_{key_prefix}"):
        for column, (title, _value) in zip(st.columns(3), panels):
            column.markdown(f"**{title}**")
    with st.container(key=f"recon_bodies_{key_prefix}"):
        for index, (column, (title, value)) in enumerate(zip(st.columns(3), panels)):
            with column:
                if index and value is None:
                    st.caption("No readable output at this noise level.")
                elif isinstance(value, np.ndarray):
                    H.zoomable(value, width=320)
                elif value == "":
                    st.caption("Empty text")
                else:
                    label = ("original", "direct", "corrected")[index]
                    text_output(value, name=label, reference=None if index == 0 else original,
                                key=f"download_{key_prefix}_{label}")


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
    with st.expander("AWGN · error positions"):
        wave = result.coded.channel
        count = len(wave.noisy_symbols)
        st.caption(f"Noise σ {number(wave.noise_stddev)} · raw BER {number(wave.ber)} · "
                   f"{count:,} of {wave.transmitted_bit_count:,} waveform samples retained. "
                   "The waveform itself is drawn in the channel section above.")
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

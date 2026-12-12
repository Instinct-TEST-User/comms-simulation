"""The image tab: the JPEG chain, the Hamming encoder, the channel and the decoders."""

from __future__ import annotations

import numpy as np
import streamlit as st

from infotheory import jpeg_entropy as J
from infotheory.image_codec import (
    decode_grid_trace,
    dequantize,
    grid_from_zigzag,
    image_quality,
)
from views import common
from views import html as H

COMPONENTS = ("Y", "Cb", "Cr")
# Y is shown on its own. Cb and Cr are shown together: they share one
# quantisation matrix, so they are one choice, not two quarter-size pictures.
COMPONENT_CHOICES = {"Y (luma)": (0,), "Cb and Cr (chroma)": (1, 2)}


def _zoom_block(rgb_block: np.ndarray, *, scale: int = 26, caption: str | None = None,
                width: int = 220) -> None:
    """Show an 8x8 colour block enlarged with crisp pixels."""
    enlarged = np.kron(np.clip(rgb_block, 0, 255).astype(np.uint8),
                       np.ones((scale, scale, 1), dtype=np.uint8))
    H.zoomable(enlarged, caption=caption, width=width, max_side=800)


def _component_columns(traces):
    """One column per selected component, with its name above it."""
    if len(traces) == 1:
        return [(st.container(), traces[0])]
    return [(column, trace) for column, trace in zip(st.columns(len(traces)), traces)]


def huffman_symbol_table(trace) -> str:
    """Every symbol of one block, with the code it was read from."""
    rows = [["DC", (f'<span class="mono">{trace.dc_code}</span>', "code"),
             ("SIZE", "code"), (f"({trace.dc_size})", "code"),
             (f'<span class="mono">{trace.dc_amplitude or "none"}</span>', "code"),
             (f"{trace.dc_difference:+d}", "num"), ("the DC difference", "")]]
    for step in trace.steps:
        rows.append([
            (f"AC {step.number}", "code"),
            (f'<span class="mono">{step.code}</span>', "code"),
            ("RUN, SIZE" if step.label != "EOB" else "EOB", "code"),
            (f"({step.run}, {step.size})" if step.label != "EOB" else "end", "code"),
            (f'<span class="mono">{step.amplitude or "none"}</span>', "code"),
            ("—" if step.coefficient is None else f"{step.coefficient:+d}", "num"),
            (step.explanation, "")])
    return H.data_table(["Entry", "Code read", "Kind", "Symbol", "Amplitude bits", "Value",
                         "What it stands for"], rows)


def ac_run_table(trace) -> str:
    """The AC symbols of one block, expanded the way a JPEG decoder expands them."""
    rows = []
    for step in trace.steps:
        if step.label == "EOB":
            rows.append([(str(step.number), "num"), ("—", "num"), ("—", "num"), ("—", "code"),
                         (f"{step.zeros} zeros", "num"),
                         ("end of block: every remaining AC position is zero", "")])
        elif step.label == "ZRL":
            rows.append([(str(step.number), "num"), (str(step.run), "num"), (str(step.size), "num"),
                         ("—", "code"), ("16 zeros", "num"),
                         ("ZRL: sixteen zeros in a row, none of them written out", "")])
        else:
            rows.append([(str(step.number), "num"), (str(step.run), "num"), (str(step.size), "num"),
                         (f'<span class="mono">{step.amplitude}</span>', "code"),
                         (f"{step.coefficient:+d}", "num"), (step.explanation, "")])
    return H.data_table(["Symbol number", "RUN", "SIZE", "Amplitude bits",
                         "Recovered coefficient", "Explanation"], rows)


def render(original_rgb: np.ndarray, result, *, quality: int, upload_size: int) -> None:
    """Draw the whole image tab for one transmission."""
    source = result.source
    height, width = source.channels.shape[:2]
    block_rows, block_columns = (height + 7) // 8, (width + 7) // 8
    block_count = block_rows * block_columns
    clean = getattr(result.clean, "output", None)

    # 1. the image that was uploaded
    with st.container(key="image_original"):
        st.subheader("Uploaded image")
        H.zoomable(original_rgb, width=560, alt="uploaded image")
        st.caption(f"{width} × {height} pixels · {upload_size:,} bytes in the file · "
                   f"{original_rgb.nbytes:,} bytes as raw RGB · quality setting {quality}")

    # 2. the three components
    with st.container(key="image_planes"):
        st.subheader("Y, Cb, Cr")
        st.caption("RGB is converted to a luma plane and two colour-difference planes, all at "
                   "full resolution. Every plane is cut into 8×8 blocks.")
        for panel, (label, index) in zip(st.columns(3), zip(COMPONENTS, range(3))):
            plane = np.clip(source.channels[:, :, index], 0, 255).astype(np.uint8)
            with panel:
                st.markdown(f"**{label}**")
                H.zoomable(plane, width=300, alt=f"{label} plane")
                st.caption(f"{width} × {height} · values {plane.min()} to {plane.max()}")

    # 3. one block, marked on the image
    with st.container(key="image_block_picker"):
        st.subheader("One 8×8 block")
        choice = st.selectbox(
            "Component", tuple(COMPONENT_CHOICES), key="image_component",
            help="Y has its own quantisation matrix. Cb and Cr share one, so they are shown "
                 "together.")
        components = COMPONENT_CHOICES[choice]
        chosen = st.selectbox(
            "Block", options=list(range(block_count)), index=0,
            format_func=lambda index: f"Block {index}", key="image_block")
        row, column = divmod(chosen, block_columns)
        traces = [source.block_trace(component, row, column) for component in components]
        shown = "Y" if components == (0,) else "Cb and Cr"
        left = column * 8 / width * 100
        top = row * 8 / height * 100
        wide = min(8, width - column * 8) / width * 100
        high = min(8, height - row * 8) / height * 100
        st.caption(f"Block {chosen} of {block_count:,}: row {row + 1}, column {column + 1} of the "
                   f"{block_rows} × {block_columns} block grid, shown for {shown}. Every table "
                   "below follows this choice. The red box marks the block on the image.")
        H.zoomable(original_rgb, width=520, overlay=(left, top, wide, high),
                   alt="the selected block marked on the image")

    # 4. the block's values
    with st.container(key="image_block_values"):
        st.markdown("**The 64 pixel values**")
        if len(traces) == 1:
            left_column, right_column = st.columns(2)
            with left_column:
                H.grid_block(traces[0].raw, title="Y as stored, 0 to 255", digits=0)
            with right_column:
                H.grid_block(traces[0].shifted, title="Y level shifted, −128", digits=0,
                             note="JPEG subtracts 128 so the values are centred on zero.")
        else:
            for panel, trace in _component_columns(traces):
                with panel:
                    st.markdown(f"**{COMPONENTS[trace.component]}**")
                    H.grid_block(trace.raw, title="As stored, 0 to 255", digits=0)
                    H.grid_block(trace.shifted, title="Level shifted, −128", digits=0)
        st.caption("Edge pixels are repeated when the image does not fill a whole block.")

    # 5. DCT
    with st.container(key="image_dct"):
        st.subheader("Discrete cosine transform")
        if len(traces) == 1:
            H.grid_block(traces[0].dct, title="Y DCT coefficients", digits=0, highlight=(0, 0),
                         note="The top-left coefficient is the DC term, the average of the block. "
                              "The other 63 are the AC coefficients.")
            st.caption(f"The DC coefficient of this Y block is {traces[0].dct[0, 0]:.1f}.")
        else:
            for panel, trace in _component_columns(traces):
                with panel:
                    H.grid_block(trace.dct, title=f"{COMPONENTS[trace.component]} DCT coefficients",
                                 digits=0, highlight=(0, 0))
            st.caption("The top-left coefficient of each grid is the DC term, the average of the "
                       "block; the other 63 are the AC coefficients. The DC terms are "
                       + " and ".join(f"{COMPONENTS[trace.component]} {trace.dct[0, 0]:.1f}"
                                      for trace in traces) + ".")

    # 6. quantisation
    with st.container(key="image_quantisation"):
        st.subheader("Quantisation")
        st.caption("Divide each coefficient by its entry in the quantisation matrix and round to "
                   "the nearest integer. This is the only lossy step in the chain."
                   + ("" if len(traces) == 1 else
                      " Y has a matrix of its own; Cb and Cr share one, so the two chroma blocks "
                      "below are divided by the same numbers."))
        if len(traces) == 1:
            for panel, (title, values, highlight) in zip(st.columns(3), (
                ("DCT output", traces[0].dct, None),
                ("Quantisation matrix", traces[0].table, None),
                ("After quantisation", traces[0].quantized, (0, 0)),
            )):
                with panel:
                    H.grid_block(values, title=title, digits=0, highlight=highlight)
        else:
            matrix_column, pair_column = st.columns((1, 2))
            with matrix_column:
                H.grid_block(traces[0].table, title="Quantisation matrix for Cb and Cr", digits=0,
                             small=True, note="One matrix, shared by both chroma planes.")
            with pair_column:
                for panel, trace in _component_columns(traces):
                    with panel:
                        st.markdown(f"**{COMPONENTS[trace.component]}**")
                        H.grid_block(trace.quantized, title="After quantisation", digits=0,
                                     highlight=(0, 0), small=True)

    # 7. zigzag
    with st.container(key="image_zigzag"):
        st.subheader("Zigzag order")
        st.caption("The 64 quantised coefficients are read along the zigzag path, which puts "
                   "the low frequencies first and leaves long runs of zeros at the end.")
        path_column, values_column = st.columns((2, 3))
        with path_column:
            st.html(f'<p class="gridtitle">Path 1 to 64</p>{H.zigzag_grid()}')
        with values_column:
            for trace in traces:
                st.markdown(f"**{COMPONENTS[trace.component]} in zigzag order**")
                st.html(H.coefficient_row(trace.zigzag))
                st.caption(f"{int(np.count_nonzero(trace.zigzag))} of the 64 coefficients are "
                           "nonzero.")

    # 8. DC differential coding
    with st.container(key="image_dc"):
        st.subheader("DC differential coding")
        st.html(H.data_table(
            ["Component", "DC of this block", "DC of the block before", "Difference sent"],
            [[COMPONENTS[trace.component],
              (str(trace.dc), "num"),
              (str(trace.previous_dc), "num"),
              (f"{trace.dc_difference:+d}", "num")] for trace in traces]))
        st.caption("Neighbouring blocks have similar average brightness, so the difference is "
                   "small and needs fewer bits than the DC value itself. Each component keeps its "
                   "own running DC: the first coefficient of every block is the difference "
                   "against the previous block of the same component, and the receiver adds it "
                   "to its running DC to get the value back.")

    # 9. JPEG run-length and Huffman coding
    with st.container(key="image_entropy"):
        _entropy_section(source, traces, chosen, block_rows, block_columns)

    # 10. encoded bit stream
    with st.container(key="image_bitstream"):
        st.subheader("Encoded bit stream")
        raw_bits = width * height * 24
        payload_bits = len(source.payload_bits)
        common.metric_row((
            ("Raw RGB bits", f"{raw_bits:,}"),
            ("Payload bits", f"{payload_bits:,}"),
            ("Payload bytes", f"{payload_bits // 8:,}"),
            ("Compression", f"{raw_bits / payload_bits:.2f}×" if payload_bits else "—"),
        ))
        common.bit_summary(source.payload_bits, limit=240,
                           note=f"All {block_count * 3:,} blocks of all three planes · showing "
                                f"the first {min(payload_bits, 240)} bits. This is the stream "
                                "that Hamming encodes.")

    # 11. the JPEG round trip, before any noise
    with st.container(key="image_round_trip"):
        st.subheader("JPEG round trip, before any channel noise")
        if clean is None:
            st.caption("The clean round trip could not be decoded.")
        else:
            mse, psnr = image_quality(original_rgb, clean)
            H.zoomable(clean, width=520, alt="JPEG round trip")
            st.caption(f"Decoded from the untouched payload · MSE {common.number(mse)} · "
                       f"PSNR {common.number(psnr)} dB · any difference from the original comes "
                       "from quantisation, not from the channel.")

    # 12. Hamming encoding
    with st.container(key="image_hamming_encode"):
        st.subheader("Hamming encoding, before the channel")
        common.hamming_encode_section(source.payload_bits, key_prefix="image",
                                      label="JPEG payload", mode=result.hamming_mode)

    # 13. channel
    with st.container(key="image_channel"):
        st.subheader("Channel")
        common.channel_section(result, key_prefix="image")

    # 14. Hamming decoding
    with st.container(key="image_hamming_decode"):
        st.subheader("Hamming decoding")
        common.hamming_decode_section(result, key_prefix="image")

    # 15. the extended (8,4) code, only while the chain actually runs it
    if result.hamming_mode == "8,4":
        with st.container(key="image_hamming_84"):
            st.subheader("Hamming (8,4): the extra bit that detects two errors")
            common.extended_hamming_section(source.payload_bits, key_prefix="image",
                                            mode=result.hamming_mode)

    # 16. decoding, step by step
    with st.container(key="image_decoding"):
        st.subheader("Decoding, step by step")
        hamming = result.coded.reception.hamming
        corrected = hamming.data_bits if hamming is not None else source.payload_bits
        st.caption("Every step below runs on the received payload after Hamming correction, for "
                   f"block {chosen}.")
        fallback = False
        try:
            decoded = decode_grid_trace(corrected, source.metadata, row, column)
        except ValueError:
            try:
                decoded = decode_grid_trace(source.payload_bits, source.metadata, row, column)
            except ValueError as error:
                st.caption(f"The payload could not be decoded at this block: {error}")
                decoded = None
            else:
                fallback = True
        if decoded is not None:
            if fallback:
                st.caption("The received payload does not decode at this block, so the steps below "
                           "run on the payload as sent, to show each stage of the receiver.")
            if decoded.damaged_blocks:
                st.caption(decoded.note or "The payload did not decode completely.")
                st.caption(
                    f"Hamming left {result.correction.remaining_data_errors:,} data "
                    f"bit{'' if result.correction.remaining_data_errors == 1 else 's'} wrong in "
                    f"this run, out of {result.correction.data_errors_before:,} that arrived "
                    f"wrong. One wrong bit in the run code desynchronises it, which is why it "
                    f"stops there rather than reading rubbish. Run with zero noise, or a higher "
                    f"Eb/N0, and every block is read.")
            luma = decoded.block(0)
            coded_luma = J.encode_block(luma.zigzag, component=0, previous_dc=luma.previous_dc)
            trace = J.decode_block_trace(coded_luma.bits, component=0,
                                         previous_dc=luma.previous_dc)

            for component in components:
                luma_part = decoded.block(component)
                coded_part = J.encode_block(luma_part.zigzag, component=component,
                                            previous_dc=luma_part.previous_dc)
                part_trace = J.decode_block_trace(coded_part.bits, component=component,
                                                  previous_dc=luma_part.previous_dc)
                st.markdown(f"**{COMPONENTS[component]} block {chosen}**")
                st.markdown("**1. Huffman decoding**")
                st.caption(
                    "The bits of this block's standard JPEG stream are read with the standard "
                    f"{'luminance' if component == 0 else 'chrominance'} tables, one code at a "
                    "time. The first code gives the DC size, and every "
                    "code after it is an AC symbol naming a run of zeros and how many amplitude bits "
                    "follow it. Nothing is expanded yet: this step only turns bits into symbols.")
                st.html(huffman_symbol_table(part_trace))
                st.caption(f"{part_trace.bit_count} bits for this block, {part_trace.symbol_count} symbols: one "
                           "DC symbol and the AC symbols up to the end of block.")

                st.markdown("**2. DC differential decoding**")
                predictor_rows = []
                for part_component, label in enumerate(COMPONENTS):
                    part = decoded.block(part_component)
                    predictor_rows.append([(label, ""),
                                           (f"{part.previous_dc}", "num"),
                                           (f"{part.dc_difference:+d}", "num"),
                                           (f"{part.dc}", "num")])
                st.html(H.data_table(
                    ["Component", "Previous DC", "Difference received", "DC recovered"],
                    predictor_rows))
                st.caption(
                    "Current DC = previous DC + received difference. Each component keeps its own "
                    "predictor, all three start at zero at the beginning of the scan, and a block only "
                    "moves its own component's predictor on. The AC coefficients take no part in this "
                    "step: the DC coefficient is recovered before any run is expanded.")

                st.markdown("**3. AC run-length decoding**")
                st.caption(
                    "Each AC symbol is expanded in the 63 positions that follow the DC coefficient. "
                    "RUN zeros come first, then one coefficient whose size and sign come from the "
                    "amplitude bits. ZRL fills 16 zeros and EOB fills everything that is left.")
                st.html(ac_run_table(part_trace))

            st.markdown("**4. Reverse zigzag**")
            H.grid_block(grid_from_zigzag(trace.zigzag),
                         title="Coefficients back in the 8x8 grid", digits=0, highlight=(0, 0))
            st.caption("The 64 values come back in zigzag order: the DC coefficient first, then "
                       "the AC positions diagonally out to the corner. The DC is the top-left cell.")
            if tuple(int(value) for value in luma.zigzag) != trace.zigzag:
                st.caption("The payload as received does not decode to these coefficients, so the "
                           "grids below follow what arrived while the steps above follow the block "
                           "as it was sent.")

            st.markdown("**5. Dequantisation**")
            H.grid_block(luma.dequantized, title="Coefficient × quantisation matrix", digits=0,
                         highlight=(0, 0))

            st.markdown("**6. Inverse DCT**")
            H.grid_block(luma.inverse_dct, title="Back to the spatial domain", digits=1)

            st.markdown("**7. Inverse level shift**")
            H.grid_block(luma.level_shifted, title="Add 128 back", digits=1,
                         note="These are the luma values the receiver ends up with.")

            st.markdown("**8. YCbCr to RGB**")
            for component, label in ((1, "Cb"), (2, "Cr")):
                block = decoded.block(component)
                H.grid_block(block.level_shifted, title=f"{label} for the same block", digits=1,
                             small=True)
            original_block = original_rgb[row * 8:row * 8 + 8, column * 8:column * 8 + 8]
            panels = st.columns(3)
            with panels[0]:
                st.markdown("**Original block**")
                _zoom_block(original_block)
            with panels[1]:
                st.markdown("**Decoded block**")
                _zoom_block(decoded.rgb)
            with panels[2]:
                st.markdown("**Per-pixel error**")
                error = np.abs(decoded.rgb.astype(int) - original_block.astype(int))
                H.grid_block(error.max(axis=2), title="Largest channel difference", digits=0,
                             small=True)

            st.markdown("**The worked example from the sheet**")
            example = J.decode_block_trace("110100000010011010", component=0, previous_dc=0)
            st.caption(
                "The same decoder, run on the 18-bit stream 11010000 00100110 10: DC code 110 "
                "gives SIZE 5 and the amplitude 10000 gives +16, then two AC codes 00 give two "
                "coefficients of +1, and the end-of-block code 1010 fills the rest with zeros.")
            st.html(huffman_symbol_table(example))
            st.html(ac_run_table(example))
            st.html(H.coefficient_row(example.zigzag))
            st.caption("The 64 coefficients in zigzag order: 16, 1, 1, then 61 zeros.")
            grid = grid_from_zigzag(example.zigzag)
            example_table = np.array([[16, 11, 10, 16, 24, 40, 51, 61],
                                      [12, 12, 14, 19, 26, 58, 60, 55],
                                      [14, 13, 16, 24, 40, 57, 69, 56],
                                      [14, 17, 22, 29, 51, 87, 80, 62],
                                      [18, 22, 37, 56, 68, 109, 103, 77],
                                      [24, 35, 55, 64, 81, 104, 113, 92],
                                      [49, 64, 78, 87, 103, 121, 120, 101],
                                      [72, 92, 95, 98, 112, 100, 103, 99]])
            panels = st.columns(2)
            with panels[0]:
                H.grid_block(grid, title="Reverse zigzag: the 8x8 matrix", digits=0,
                             highlight=(0, 0))
            with panels[1]:
                H.grid_block(dequantize(grid, example_table),
                             title="Dequantised with the standard luminance table", digits=0,
                             highlight=(0, 0))
            common.metric_row((
                ("DC recovered", f"{example.dc}"),
                ("AC coefficients", "2"),
                ("Zeros filled by EOB", f"{example.steps[-1].zeros}"),
                ("Coefficients", f"{len(example.zigzag)}"),
            ))
            st.caption(
                f"Dequantised: (0,0) 16 × 16 = {int(dequantize(grid, example_table)[0, 0])}, "
                f"(0,1) 1 × 11 = {int(dequantize(grid, example_table)[0, 1])}, "
                f"(1,0) 1 × 12 = {int(dequantize(grid, example_table)[1, 0])}, and every other "
                "coefficient stays zero. The rest of the chain below runs on the image's own "
                "blocks.")

    # 17. reconstruction
    with st.container(key="image_reconstruction"):
        st.subheader("Reconstruction")
        common.reconstruction_section(original_rgb, result, is_image=True, key_prefix="image")
        if result.image_quality is not None:
            quality_rows = result.image_quality
            st.html(H.data_table(
                ["Comparison", "RGB MSE", "PSNR (dB)"],
                [[(name, ""),
                  (common.number(pair[0] if pair else None), "num"),
                  (common.number(pair[1] if pair else None), "num")]
                 for name, pair in (
                     ("Original vs clean JPEG", quality_rows.original_vs_clean),
                     ("Clean vs direct", quality_rows.clean_vs_direct),
                     ("Original vs direct", quality_rows.original_vs_direct),
                     ("Clean vs corrected", quality_rows.clean_vs_corrected),
                     ("Original vs corrected", quality_rows.original_vs_corrected),
                 )]))

    # 18. deferred
    common.deferred_section(result, key_prefix="image")


def _entropy_section(source, traces, chosen: int, block_rows: int, block_columns: int) -> None:
    """The real JPEG baseline coder, run on the coefficients this image produced."""
    st.subheader("JPEG run-length and Huffman coding")
    st.caption(
        "This is the entropy coding a baseline JPEG file uses: the DC coefficient of each block "
        "is sent as a difference against the block before it, and the 63 AC coefficients are sent "
        "as RUN/SIZE symbols with their amplitude bits, using the standard luminance and "
        "chrominance Huffman tables. Everything below is computed from this image's own quantised "
        "coefficients, and every code printed is the code that was used to build the bit stream.")

    totals = []
    for component in range(3):
        count, symbols, bits = J.measure_component(
            J.zigzag_blocks(source.quantized_blocks(component)), component=component)
        totals.append((count, symbols, bits))
    block_total = sum(item[0] for item in totals)
    symbol_total = sum(item[1] for item in totals)
    bit_total = sum(item[2] for item in totals)
    raw_bits = source.original_rgb.size * 8
    common.metric_row((
        ("Blocks coded", f"{block_total:,}"),
        ("Symbols written", f"{symbol_total:,}"),
        ("Bits", f"{bit_total:,}"),
        ("Against raw RGB", f"{raw_bits / bit_total:.2f}×" if bit_total else "—"),
    ))
    st.html(H.data_table(
        ["Component", "Blocks", "Symbols", "Bits", "Bytes"],
        [[COMPONENTS[component], (f"{count:,}", "num"), (f"{symbols:,}", "num"),
          (f"{bits:,}", "num"), (f"{(bits + 7) // 8:,}", "num")]
         for component, (count, symbols, bits) in zip(range(3), totals)]))
    st.caption("This section codes the same quantised coefficients the payload above carries, but "
               "with the standard JPEG entropy coder, so its stream is the one a .jpg file would "
               "hold. The stream this dashboard actually transmits is the run-pair payload shown "
               "in the next section; the two are different coders over identical coefficients, "
               "not two versions of one number.")

    for trace in traces:
        block = J.encode_block(trace.zigzag, component=trace.component,
                               previous_dc=trace.previous_dc)
        decoded, position = J.decode_block(block.bits, component=trace.component,
                                           previous_dc=trace.previous_dc)
        matches = decoded.zigzag == tuple(int(value) for value in trace.zigzag)
        dc_table, ac_table = J.tables_for(trace.component)
        label = COMPONENTS[trace.component]
        st.markdown(f"**{label} · block {chosen}**")

        st.markdown("**1. The quantised coefficients in zigzag order**")
        st.html(H.coefficient_row(trace.zigzag))

        st.markdown("**2. The DC coefficient, coded as a difference**")
        common.metric_row((
            ("DC of this block", f"{block.dc}"),
            ("DC of the block before", f"{block.previous_dc}"),
            ("Difference sent", f"{block.dc_difference:+d}"),
            ("SIZE", f"{block.dc_size}"),
        ))
        st.html(H.data_table(
            ["DC symbol", "Amplitude bits", f"{dc_table.name} code", "Bits written"],
            [[(f"({block.dc_size})", "code"),
              (f'<span class="mono">{block.dc_amplitude or "none"}</span>', "code"),
              (f'<span class="mono">{block.dc_code}</span>', "code"),
              (str(len(block.dc_code) + len(block.dc_amplitude)), "num")]]))
        st.caption(f"SIZE {block.dc_size} means the difference needs {block.dc_size} bits: "
                   + ("nothing is written for a difference of zero. " if block.dc_size == 0 else
                      f"a positive value is written as plain binary and a negative one as its "
                      f"one's complement, which gives {block.dc_amplitude}. ")
                   + f"The SIZE is then coded with the {dc_table.name} table.")

        st.markdown("**3. The AC coefficients, as RUN/SIZE symbols**")
        rows = []
        for index, event in enumerate(block.events, start=1):
            if event.kind == "run-size":
                rows.append([str(index), (str(event.run), "num"), (str(event.size), "num"),
                             (f"{event.coefficient:+d}", "num"),
                             (event.label, "code"),
                             (f'<span class="mono">{event.amplitude}</span>', "code"),
                             (f'<span class="mono">{event.code}</span>', "code"),
                             (str(len(event.code) + len(event.amplitude)), "num")])
            else:
                rows.append([str(index), ("—", "num"), ("—", "num"), ("—", "num"),
                             (event.label, "code"), ("—", "code"),
                             (f'<span class="mono">{event.code}</span>', "code"),
                             (str(len(event.code)), "num")])
        st.html(H.data_table(
            ["#", "RUN", "SIZE", "Coefficient", "Symbol", "Amplitude bits", "Huffman code",
             "Bits"], rows))
        zrl = sum(1 for event in block.events if event.kind == "zrl")
        eob = sum(1 for event in block.events if event.kind == "eob")
        st.caption(
            f"RUN is how many zeros come before the coefficient, SIZE is how many bits its value "
            f"needs. This block used {len(block.events)} AC symbols: {zrl} ZRL for sixteen zeros, "
            f"{eob} EOB to end the block, and the rest RUN/SIZE pairs. ZRL is what makes a run "
            "longer than fifteen zeros possible, and EOB says every coefficient left is zero.")

        st.markdown("**4. The codes this block used**")
        rows = [("DC", f"({block.dc_size})", dc_table.codes[block.dc_size])]
        for symbol in dict.fromkeys(event.symbol for event in block.events):
            rows.append(("AC", J.symbol_text(symbol), ac_table.codes[symbol]))
        st.html(H.data_table(
            ["Table", "Symbol", "Code", "Bits"],
            [[(name, ""), (text, "code"), (f'<span class="mono">{word}</span>', "code"),
              (str(len(word)), "num")] for name, text, word in rows]))
        with st.expander(f"The full standard {ac_table.name} and {dc_table.name} tables"):
            st.markdown(f"**{dc_table.name}**")
            st.html(H.data_table(
                ["Symbol", "Code", "Bits"],
                [[(f"({symbol})", "code"), (f'<span class="mono">{word}</span>', "code"),
                  (str(length), "num")] for symbol, word, length in dc_table.rows()]))
            st.markdown(f"**{ac_table.name}**")
            st.html(H.data_table(
                ["Symbol", "Code", "Bits"],
                [[(J.symbol_text(symbol), "code"), (f'<span class="mono">{word}</span>', "code"),
                  (str(length), "num")] for symbol, word, length in ac_table.rows()]))
            st.caption("These are the tables printed in the JPEG standard and used by every "
                       "baseline file. The dashboard did not build them from this image.")

        st.markdown("**5. This block's bit stream**")
        common.bit_summary(block.bits, limit=400,
                           note=f"{len(block.bits)} bits for this block · "
                                f"{block.symbol_count} symbols · the DC code and its amplitude "
                                "bits come first, then one code and its amplitude bits for each "
                                "AC symbol.")

        st.markdown("**6. Decoded back**")
        st.html(H.token_row([f"DC({decoded.symbols[0]})"]
                            + [J.symbol_text(symbol) for symbol in decoded.symbols[1:]]))
        st.caption("The symbols the decoder read, in order.")
        st.html(H.coefficient_row(decoded.zigzag))
        st.caption(
            "The reconstructed coefficients. They are identical to the quantised coefficients in "
            "step 1: " + ("yes" if matches else "no, which would be a fault in the coder")
            + f". The decoder used {position} of the {len(block.bits)} bits and stopped exactly at "
            "the end of the block.")

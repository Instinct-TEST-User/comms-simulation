"""The image tab: the JPEG chain, the Hamming encoder, the channel and the decoders."""

from __future__ import annotations

import numpy as np
import streamlit as st

from infotheory.image_codec import decode_grid_trace, image_quality
from views import common
from views import html as H

COMPONENTS = ("Y", "Cb", "Cr")


def _zoom_block(rgb_block: np.ndarray, *, scale: int = 26, caption: str | None = None,
                width: int = 220) -> None:
    """Show an 8x8 colour block enlarged with crisp pixels."""
    enlarged = np.kron(np.clip(rgb_block, 0, 255).astype(np.uint8),
                       np.ones((scale, scale, 1), dtype=np.uint8))
    H.zoomable(enlarged, caption=caption, width=width, max_side=800)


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
        chosen = st.selectbox(
            "Block", options=list(range(block_count)), index=0,
            format_func=lambda index: f"Block {index}", key="image_block")
        row, column = divmod(chosen, block_columns)
        trace = source.block_trace(0, row, column)
        left = column * 8 / width * 100
        top = row * 8 / height * 100
        wide = min(8, width - column * 8) / width * 100
        high = min(8, height - row * 8) / height * 100
        st.caption(f"Block {chosen} is the luma block in row {row + 1}, column {column + 1} of "
                   f"the {block_rows} × {block_columns} block grid. The red box marks it on the "
                   "image.")
        H.zoomable(original_rgb, width=520, overlay=(left, top, wide, high),
                   alt="the selected block marked on the image")

    # 4. the block's values
    with st.container(key="image_block_values"):
        st.markdown("**The 64 pixel values**")
        left_column, right_column = st.columns(2)
        with left_column:
            H.grid_block(trace.raw, title="As stored, 0 to 255", digits=0)
        with right_column:
            H.grid_block(trace.shifted, title="Level shifted, −128", digits=0,
                         note="JPEG subtracts 128 so the values are centred on zero.")
        st.caption("Edge pixels are repeated when the image does not fill a whole block.")

    # 5. DCT
    with st.container(key="image_dct"):
        st.subheader("Discrete cosine transform")
        H.grid_block(trace.dct, title="DCT coefficients", digits=0, highlight=(0, 0),
                     note="The top-left coefficient is the DC term, the average of the block. "
                          "The other 63 are the AC coefficients.")
        st.caption(f"The DC coefficient of this block is {trace.dct[0, 0]:.1f}.")

    # 6. quantisation
    with st.container(key="image_quantisation"):
        st.subheader("Quantisation")
        st.caption("Divide each coefficient by its entry in the quantisation matrix and round to "
                   "the nearest integer. This is the only lossy step in the chain.")
        for panel, (title, values, digits, highlight) in zip(st.columns(3), (
            ("DCT output", trace.dct, 0, None),
            ("Quantisation matrix", trace.table, 0, None),
            ("After quantisation", trace.quantized, 0, (0, 0)),
        )):
            with panel:
                H.grid_block(values, title=title, digits=digits, highlight=highlight)

    # 7. zigzag
    with st.container(key="image_zigzag"):
        st.subheader("Zigzag order")
        st.caption("The 64 quantised coefficients are read along the zigzag path, which puts "
                   "the low frequencies first and leaves long runs of zeros at the end.")
        left_column, right_column = st.columns((2, 3))
        with left_column:
            st.html(f'<p class="gridtitle">Path 1 to 64</p>{H.zigzag_grid()}')
        with right_column:
            st.markdown("**The 64 values in zigzag order**")
            st.code(" ".join(map(str, trace.zigzag)), language=None)
        st.caption(f"{int(np.count_nonzero(trace.zigzag))} of the 64 coefficients are nonzero.")

    # 8. DC differential coding
    with st.container(key="image_dc"):
        st.subheader("DC differential coding")
        common.metric_row((
            ("DC of this block", f"{trace.dc}"),
            ("DC of the block before", f"{trace.previous_dc}"),
            ("Difference sent", f"{trace.dc_difference:+d}"),
        ))
        st.caption("Neighbouring blocks have similar average brightness, so the difference is "
                   "small and needs fewer bits than the DC value itself. This is what the "
                   "payload carries: the first coefficient of every block is the difference "
                   "against the previous block of the same component, and the receiver adds it "
                   "to its running DC to get the value back.")

    # 9. run-length coding
    with st.container(key="image_runs"):
        st.subheader("Run-length coding")
        st.caption("The zigzag sequence is written as runs: how many equal coefficients in a "
                   "row, then the value. A run that reaches 64 values ends the block, which is "
                   "the end-of-block marker.")
        st.html(f'<div class="tablewrap">{H.pairs_table(trace.runs, trace.words)}</div>')
        st.caption(f"{len(trace.runs)} runs for this block instead of 64 numbers.")

    # 10. Huffman coding
    with st.container(key="image_huffman"):
        st.subheader("Huffman coding")
        st.caption("Each run symbol is replaced by a Huffman codeword. The code is built over "
                   "every symbol in the image, so the table below lists the codewords this "
                   "block uses.")
        symbols = list(dict.fromkeys(trace.runs))
        rows = []
        for run in symbols:
            word = source.codebook[run]
            rows.append([str(run[0]), str(run[1]), (f'<span class="mono">{word}</span>', "code"),
                         str(len(word))])
        st.html(H.data_table(["Run", "Coefficient", "Codeword", "Bits"], rows))
        st.caption(f"The whole image uses {len(source.codebook):,} distinct run symbols.")
        st.markdown("**This block as bits**")
        common.bit_summary(trace.bits, limit=240,
                           note=f"{len(trace.bits):,} bits for this block.")

    # 11. encoded bit stream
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

    # 12. the JPEG round trip, before any noise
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

    # 13. Hamming encoding
    with st.container(key="image_hamming_encode"):
        st.subheader("Hamming encoding, before the channel")
        common.hamming_encode_section(source.payload_bits, key_prefix="image",
                                      label="JPEG payload", mode=result.hamming_mode)

    # 14. channel
    with st.container(key="image_channel"):
        st.subheader("Channel")
        common.channel_section(result, key_prefix="image")

    # 15. decoding, step by step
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
            luma = decoded.block(0)

            st.markdown("**1. Huffman decoding**")
            st.caption(f"The bits are read until {len(luma.pairs)} run symbols are recovered.")
            st.html(H.data_table(
                ["#", "Run", "Coefficient"],
                [[str(index + 1), str(run), str(value)]
                 for index, (run, value) in enumerate(luma.pairs)]))

            st.markdown("**2. Run-length decoding**")
            st.code(" ".join(map(str, luma.zigzag)), language=None)
            st.caption("The runs are expanded back into the 64 values in zigzag order.")

            st.markdown("**3. DC differential decoding**")
            common.metric_row((
                ("Previous DC", f"{luma.previous_dc}"),
                ("Difference received", f"{luma.dc_difference:+d}"),
                ("DC recovered", f"{luma.dc}"),
            ))
            st.caption("The difference is added to the previous block's DC. The decoder keeps "
                       "one running DC per plane.")

            st.markdown("**4. Reverse zigzag**")
            H.grid_block(luma.quantized, title="Coefficients back in the 8×8 grid",
                         digits=0, highlight=(0, 0))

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

    # 16. reconstruction
    with st.container(key="image_reconstruction"):
        st.subheader("Reconstruction")
        common.reconstruction_section(original_rgb, result, is_image=True)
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

    # 17. deferred
    common.deferred_section(result, key_prefix="image")

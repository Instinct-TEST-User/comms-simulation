"""Interactive dashboard for the source coding and channel simulator."""

from difflib import SequenceMatcher
from html import escape
from io import BytesIO
from math import isinf

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from infotheory.frame import DEFAULT_MAX_FRAME_BYTES, DEFAULT_MAX_IMAGE_PIXELS
from infotheory.image_codec import EncodedImage
from infotheory.pipeline import DEFAULT_MAX_TEXT_BYTES, PipelineResult, transmit_image, transmit_text
from infotheory.text_codec import TextEncoding, decode_utf8

import theme as visual

ALGORITHMS = {"Shannon-Fano": "shannon-fano", "Huffman": "huffman"}
DIAGNOSTIC_MAX = 4096
MAX_UPLOAD_IMAGE_PIXELS = 40_000_000
TEXT_PREVIEW = 4096
BIT_WINDOW = 240
MIB = 1024 * 1024


class UploadError(ValueError):
    """An upload cannot be used as a simulation input."""


def _check_size(size, limit):
    if size > limit:
        raise UploadError(f"Input exceeds the size limit of {limit:,} bytes.")


def load_text(data: bytes, *, max_bytes: int = DEFAULT_MAX_TEXT_BYTES) -> str:
    """Validate an upload size and decode strict UTF-8, with optional BOM."""
    _check_size(len(data), max_bytes)
    return decode_utf8(data)


def load_image(
    data: bytes, *, max_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> np.ndarray:
    """Read a PNG/JPEG as oriented RGB, downscaling anything above the limit."""
    return load_image_with_note(data, max_bytes=max_bytes, max_pixels=max_pixels)[0]


def load_image_with_note(
    data: bytes, *, max_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    max_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
) -> tuple[np.ndarray, str | None]:
    """Read a phone-sized PNG/JPEG, downscaling it to the simulation size.

    Ordinary phone photos are tens of megapixels. Instead of refusing them, the
    image is scaled down to the pixel budget the simulator can handle, and the
    caller is told what happened so the dashboard can say it out loud.
    """
    _check_size(len(data), max_bytes)
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
            # Pillow has read the dimensions but has not decoded the pixel data.
            if image.width * image.height > MAX_UPLOAD_IMAGE_PIXELS:
                raise UploadError(
                    f"Image exceeds the limit of {MAX_UPLOAD_IMAGE_PIXELS:,} pixels.")
            oriented = ImageOps.exif_transpose(image)
            note = None
            if oriented.width * oriented.height > max_pixels:
                scale = (max_pixels / (oriented.width * oriented.height)) ** 0.5
                size = (max(1, round(oriented.width * scale)), max(1, round(oriented.height * scale)))
                # Rounding can land one pixel over the budget; step down until it fits.
                while size[0] * size[1] > max_pixels:
                    size = (max(1, size[0] - 1), max(1, size[1] - 1))
                note = (f"Downscaled from {oriented.width}×{oriented.height} to "
                        f"{size[0]}×{size[1]} pixels for the simulation.")
                oriented = oriented.resize(size, Image.LANCZOS)
            rgba = oriented.convert("RGBA")
            white = Image.new("RGBA", rgba.size, "white")
            return np.array(Image.alpha_composite(white, rgba).convert("RGB")), note
    except UploadError:
        raise
    except Image.DecompressionBombError as error:
        raise UploadError(
            f"Image exceeds the limit of {MAX_UPLOAD_IMAGE_PIXELS:,} pixels.") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise UploadError("Upload a readable PNG or JPEG image.") from error


def _upload_data(upload):
    if upload is None:
        raise UploadError("Choose a file before running the simulation.")
    _check_size(upload.size, DEFAULT_MAX_TEXT_BYTES)
    return upload.getvalue()


def _seed(value):
    value = value.strip()
    if not value:
        return None
    if not value.isascii() or not value.isdecimal():
        raise ValueError("Seed must be a nonnegative integer or blank.")
    return int(value)


def _style():
    visual.apply()


def _input_form():
    st.header("Configure a transmission")
    mode = st.radio("Input type", ("Typed text", "UTF-8 file", "Image"), horizontal=True)
    st.caption(f"Limits · 16 MiB per input · images are downscaled to "
               f"{DEFAULT_MAX_IMAGE_PIXELS:,} pixels · 2 MiB per source frame")
    with st.form("transmission"):
        source, channel = st.columns((3, 2), gap="large")
        with source:
            if mode == "Typed text":
                value = st.text_area("Message", height=160, placeholder="Type or paste a message.")
            elif mode == "UTF-8 file":
                value = st.file_uploader("UTF-8 text file", type=["txt"], max_upload_size=16)
            else:
                value = st.file_uploader("PNG or JPEG image", type=["png", "jpg", "jpeg"], max_upload_size=16)

            if mode == "Image":
                quality = st.slider("Image quality", 1, 100, 50)
                st.caption("Each block's DC coefficient is coded as a difference from the previous block in "
                           "the same component, and the AC coefficients as (run, size) pairs, the way JPEG does.")
            else:
                algorithm = st.selectbox("Text algorithm", tuple(ALGORITHMS))

        with channel:
            eb_n0 = st.number_input("Eb/N0 (dB)", value=4.0, step=0.5,
                                    help="Energy per logical frame bit divided by the noise spectral density.")
            hamming_mode = st.radio(
                "Hamming code", ("7,4", "8,4"), horizontal=True,
                format_func=lambda mode: f"Hamming ({mode})",
                help="(7,4) corrects one flipped bit per codeword. (8,4) adds an overall parity bit: "
                     "four data bits still cost eight transmitted bits, and it can tell a double error "
                     "from a single one instead of miscorrecting it.")
            zero_noise = st.checkbox("Zero-noise mode")
            seed = st.text_input("Random seed", placeholder="Leave blank to generate a seed")
            diagnostic_limit = st.number_input("Diagnostic storage limit", 0, DIAGNOSTIC_MAX, 128, step=1,
                                               help="Maximum positions, samples and Hamming records retained per list.")
        submitted = st.form_submit_button("Run transmission", type="primary")
    if not submitted:
        return

    st.session_state.pop("simulation", None)
    try:
        with st.spinner("Encoding, transmitting and decoding the frame…"):
            options = dict(eb_n0_db=eb_n0, zero_noise=zero_noise, seed=_seed(seed),
                           diagnostic_limit=diagnostic_limit, hamming_diagnostic_limit=diagnostic_limit,
                           hamming_mode=hamming_mode, use_frame=False)
            if mode == "Image":
                rgb, image_note = load_image_with_note(_upload_data(value))
                st.session_state.image_note = image_note
                result = transmit_image(rgb, quality=quality, **options)
                original = result.source.original_rgb
            else:
                original = value if mode == "Typed text" else load_text(_upload_data(value))
                result = transmit_text(original, ALGORITHMS[algorithm], **options)
            st.session_state.simulation = (original, result)
            st.session_state.hamming_mode = hamming_mode
    except UnicodeDecodeError:
        st.warning("The uploaded text file is not valid UTF-8.")
    except UnicodeEncodeError:
        st.warning("The message contains a character that cannot be encoded as UTF-8.")
    except ValueError as error:
        st.warning(str(error))


def _highlight(reference, value):
    """Escape the text and mark the characters that differ from the original."""
    matcher = SequenceMatcher(None, reference, value, autojunk=False)
    pieces = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        chunk = escape(value[j1:j2])
        if not chunk:
            continue
        if tag in ("replace", "insert"):
            pieces.append(f'<span class="failed">{chunk}</span>')
        else:
            pieces.append(chunk)
    return "".join(pieces)


def _output(value, name, reference=None):
    if isinstance(value, str):
        if value == "":
            st.caption("Empty text")
        else:
            preview = value[:TEXT_PREVIEW]
            if isinstance(reference, str):
                body = _highlight(reference[:len(preview)], preview)
            else:
                body = escape(preview)
            st.html(f'<pre class="signal-text" dir="auto"><span>{body}</span></pre>')
            if len(value) > TEXT_PREVIEW:
                st.caption(f"Showing the first {TEXT_PREVIEW:,} characters.")
                st.download_button("Download full text", value.encode("utf-8"),
                                   file_name=f"{name.lower()}.txt", mime="text/plain",
                                   key=f"download_{name}", on_click="ignore")
    elif isinstance(value, np.ndarray):
        st.image(value, width="stretch")


def _bit_window(bits, marked=(), count=BIT_WINDOW):
    """A bounded window of bits in groups of eight, with marked positions highlighted."""
    window = bits[:count]
    marks = set(marked)
    groups = []
    for start in range(0, len(window), 8):
        chunk = window[start:start + 8]
        groups.append("".join(
            f'<span class="flipped">{bit}</span>' if start + offset in marks else bit
            for offset, bit in enumerate(chunk)
        ))
    return f'<pre class="signal-text bits" dir="ltr">{" ".join(groups)}</pre>'


def _source_bits(source):
    return source.encoded_bits if isinstance(source, TextEncoding) else source.payload_bits


def _bitstream(result, hamming_mode="7,4"):
    bits = _source_bits(result.source)
    st.subheader("Encoded bitstream")
    st.html(_bit_window(bits))
    expansion = "7/4" if hamming_mode == "7,4" else "2x"
    st.caption(f"Source payload {len(bits):,} bits · showing the first {min(len(bits), BIT_WINDOW):,}. "
               f"Hamming ({hamming_mode}) coding expands this {expansion} before transmission.")


def _received_bits(result):
    wave = result.direct.channel
    st.subheader("Received bits")
    st.html(_bit_window(wave.received_bits, wave.error_positions))
    st.caption(f"{wave.error_count:,} of {wave.transmitted_bit_count:,} transmitted bits flipped "
               f"(raw BER {_number(wave.ber)}) · red marks a flipped bit · showing the first "
               f"{min(wave.transmitted_bit_count, BIT_WINDOW):,} bits.")


def _reconstructions(original, result, hamming_mode="7,4"):
    st.subheader("Reconstruction")
    if st.session_state.get("image_note"):
        st.caption(st.session_state["image_note"])
    st.caption(f"One transmission: input -> source coding -> Hamming ({hamming_mode}) -> AWGN -> "
               "received bits -> "
               "(a) Hamming decoder & error correction -> corrected decoding, "
               "(b) direct decoding without correction -> corrupted output. "
               "Both receivers read the same received bits.")
    panels = (
        ("Original", original),
        ("Corrupted output - direct decoding, no correction", result.direct.reception.output),
        ("Corrected output - Hamming decoder & error correction", result.coded.reception.output),
    )
    # Titles get their own row so a wrapped title cannot push its panel down.
    with st.container(key="recon_titles"):
        for column, (title, _) in zip(st.columns(3), panels):
            column.markdown(f"**{title}**")
    with st.container(key="recon_bodies"):
        for index, (column, (title, value)) in enumerate(zip(st.columns(3), panels)):
            with column:
                if index and value is None:  # only the two receivers can be unreadable
                    st.caption("No readable output at this noise level.")
                else:
                    _output(value, title, reference=original if index else None)


def _number(value, places=4):
    if value is None:
        return "Unavailable"
    if isinf(value):
        return "∞"
    return f"{value:.{places}g}"


def _measurements(result, hamming_mode="7,4"):
    st.subheader("Channel comparison")
    st.dataframe([
        {"Path": name, "Rate": f"{branch.channel.rate:.4g}",
         "Transmitted bits": branch.channel.transmitted_bit_count,
         "Channel errors": branch.channel.error_count, "Channel BER": _number(branch.channel.ber),
         "Data errors after reception": branch.frame_bit_errors,
         "Data BER": _number(branch.frame_ber)}
        for name, branch in (("Direct / Uncoded", result.direct), ("Hamming Coded", result.coded))
    ], hide_index=True)
    st.caption("Both receivers read the same received bits, so the channel columns are identical; "
               "the last two columns show what each one ends up with.")
    _received_bits(result)
    correction = result.correction
    st.subheader(f"Hamming correction · {correction.status}")
    for column, (label, value) in zip(st.columns(4), (
        ("Corrected data bits", correction.corrected_data_bits),
        ("Remaining data errors", correction.remaining_data_errors),
        ("New data errors", correction.newly_introduced_data_errors),
        ("Parity errors", correction.parity_bit_errors),
    )):
        column.metric(label, value)
    caption = f"Before Hamming correction · {correction.data_errors_before:,} data errors."
    if correction.detected_uncorrectable_blocks:
        # Only the extended code can prove a block holds a double error and refuse it.
        caption += (f" {correction.detected_uncorrectable_blocks:,} blocks were proved to hold "
                    "double errors and left uncorrected.")
    st.caption(caption)

    if result.image_quality is not None:
        quality = result.image_quality
        st.subheader("Image quality")
        st.dataframe([
            {"Comparison": name, "RGB MSE": _number(pair[0] if pair is not None else None),
             "PSNR (dB)": _number(pair[1] if pair is not None else None)}
            for name, pair in (
                ("Original vs Clean", quality.original_vs_clean),
                ("Clean vs Direct", quality.clean_vs_direct),
                ("Original vs Direct", quality.original_vs_direct),
                ("Clean vs Coded", quality.clean_vs_corrected),
                ("Original vs Coded", quality.original_vs_corrected),
            )
        ], hide_index=True)


def _text_diagnostics(source):
    stats = source.statistics
    with st.expander("Text source coding"):
        for column, (label, value) in zip(st.columns(3), (
            ("Entropy (bits/symbol)", stats.entropy),
            ("Average length (bits/symbol)", stats.average_code_length),
            ("Coding efficiency", stats.efficiency),
        )):
            column.metric(label, _number(value))
        if not stats.frequencies:
            st.caption("The empty message has no symbols or codewords.")
            return
        st.dataframe([
            {"Symbol": repr(symbol), "Code point": f"U+{ord(symbol):04X}",
             "Frequency": count, "Probability": stats.probabilities[symbol], "Codeword": source.codebook[symbol]}
            for symbol, count in stats.frequencies.items()
        ], hide_index=True)


def _image_diagnostics(source, clean=None, clean_quality=None):
    st.subheader("JPEG compression")
    st.caption("RGB -> YCbCr -> 8x8 blocks + DCT -> quantization -> zigzag, DC differences, "
               "(run, size) pairs and Huffman coding. These are the stages the simulation actually "
               "runs on the uploaded image.")
    planes = st.columns(3)
    for column, (label, index) in zip(planes, (
        ("Y · luma", 0), ("Cb · blue difference", 1), ("Cr · red difference", 2),
    )):
        with column:
            st.markdown(f"**{label}**")
            st.image(np.clip(source.channels[:, :, index], 0, 255).astype(np.uint8),
                     clamp=True, width="stretch")

    height, width = source.channels.shape[:2]
    blocks = ((height + 7) // 8) * ((width + 7) // 8)
    stats = source.statistics
    tables = source.metadata["quantization_tables"]
    left, right = st.columns(2)
    left.markdown("**Quantization table · luma**")
    left.dataframe(np.asarray(tables[0]), hide_index=True)
    right.markdown("**Quantization table · chroma**")
    right.dataframe(np.asarray(tables[1]), hide_index=True)
    st.subheader("Size at each stage")
    st.dataframe([
        {"Stage": "Original RGB", "What it holds": f"{width}×{height} pixels, 24 bits each",
         "Bits": stats["rgb_bits"]},
        {"Stage": "YCbCr, 8×8 blocks", "What it holds": f"{blocks:,} blocks per component, 64 values each",
         "Bits": blocks * 3 * 64 * 8},
        {"Stage": "Entropy-coded payload",
         "What it holds": "DC differences and (run, size) pairs, Huffman codewords",
         "Bits": stats["payload_bits"]},
        {"Stage": "Source frame", "What it holds": "header, tables and payload",
         "Bits": stats["frame_bits"]},
    ], hide_index=True)
    st.caption(f"Payload is {stats['payload_ratio']:.2f}x smaller than the raw RGB bits.")

    if clean is not None:
        st.subheader("JPEG round trip, before any channel noise")
        caption = ("What the JPEG stage alone produced from the uploaded image. Any difference from the "
                   "original comes from quantization, not from the channel.")
        if clean_quality is not None and not isinf(clean_quality[1]):
            caption += f" PSNR against the original: {clean_quality[1]:.2f} dB."
        st.caption(caption)
        st.image(np.asarray(clean), clamp=True, width=680)

    st.subheader("One block, stage by stage")
    component, row, column = st.columns(3)
    channel = component.selectbox("Component", ("Y", "Cb", "Cr"))
    rows, columns = (height + 7) // 8, (width + 7) // 8
    # Use a dimension-specific key so a new image starts with valid coordinates.
    block_row = row.number_input("Block row", 1, rows, value=1, key=f"block_row_{rows}")
    block_column = column.number_input("Block column", 1, columns, value=1, key=f"block_column_{columns}")
    block = source.inspect_block(("Y", "Cb", "Cr").index(channel), block_row - 1, block_column - 1)
    st.caption("RGB is converted to full-resolution YCbCr. Edge pixels are replicated to complete the block.")
    for labels in (
        (("YCbCr input", block["shifted"] + 128), ("Level shifted", block["shifted"])),
        (("DCT coefficients", block["dct"]), ("Quantization table", block["table"])),
        (("Quantized coefficients", block["quantized"]), ("Dequantized coefficients", block["dequantized"])),
        (("Reconstructed component", block["reconstructed"]),),
    ):
        for panel, (label, matrix) in zip(st.columns(len(labels)), labels):
            panel.markdown(f"**{label}**")
            panel.dataframe(np.round(matrix, 3), hide_index=True)
    st.subheader("Zigzag order")
    st.code(" ".join(map(str, block["zigzag"])), language=None)
    st.subheader("DC difference and (run, size) tokens for this block")
    st.caption(f"DC coefficient {int(block['zigzag'][0])} · predictor {block['predictor']} "
               f"(previous block, same component) · difference {block['dc_difference']} "
               f"· size category {block['dc_symbol']}.")
    st.dataframe(
        [{"Token": f"DC · size {block['dc_symbol']}", "Extra bits": block["dc_value_bits"],
          "Codeword": block["dc_word"]}]
        + [{"Token": ({(0, 0): "AC · EOB (run 0, size 0)",
                       (15, 0): "AC · ZRL (run 16, size 0)"}.get(symbol)
                      or f"AC · run {symbol[0]}, size {symbol[1]}"),
            "Extra bits": extra, "Codeword": word}
           for (_, symbol, extra), word in zip(block["tokens"][1:], block["ac_words"])],
        hide_index=True)


def _positions(label, positions, total, truncated):
    summary = f"{label} · {total:,} total"
    if truncated:
        summary += f" · showing {len(positions):,} (truncated)"
    st.markdown(f"**{summary}**")
    if positions:
        st.code(", ".join(map(str, positions)), language=None)


def _awgn_diagnostics(result):
    with st.expander("AWGN · waveform and bit errors"):
        selected = st.radio("Waveform path", ("Direct / Uncoded", "Hamming Coded"), horizontal=True)
        branch = result.direct if selected == "Direct / Uncoded" else result.coded
        wave = branch.channel
        count = len(wave.noisy_symbols)
        st.caption(f"Noise σ {_number(wave.noise_stddev)} · Raw BER {_number(wave.ber)} · "
                   f"{count:,} of {wave.transmitted_bit_count:,} waveform samples retained.")
        if count:
            st.line_chart({"Transmitted": wave.transmitted_symbols, "Noise": wave.noise_samples,
                           "Received": wave.noisy_symbols, "Decision threshold": np.zeros(count)},
                          x_label="Transmitted bit index", y_label="Amplitude", height=220)
        st.caption("Hard decision · 0 at or above the zero threshold, 1 below it.")
        _positions("Raw channel errors (transmitted indices)", wave.error_positions,
                   wave.error_count, branch.raw_error_positions_truncated)
        _positions("Frame errors (logical indices)", branch.frame_error_positions,
                   branch.frame_bit_errors, branch.frame_error_positions_truncated)


def _hamming_diagnostics(result, hamming_mode="7,4"):
    with st.expander("Hamming · syndromes and correction attempts"):
        stats = result.correction
        decoded = result.coded.reception.hamming
        st.caption("A nonzero syndrome indicates an attempted flip. The simulation compares with the original to measure success.")
        if decoded is not None:
            width = 7 if hamming_mode == "7,4" else 8
            total = result.coded.channel.transmitted_bit_count // width
            st.caption(f"{decoded.indicated_block_count:,} blocks with a nonzero syndrome · "
                       f"{len(decoded.blocks):,} of {total:,} block records retained.")
            if decoded.blocks:
                st.dataframe([
                    {"Block index": index, "Received": block.received_block, "Syndrome": block.syndrome,
                     f"Attempted flip (1–{width})": (
                         "refused" if block.detected_uncorrectable else block.corrected_bit_position),
                     "After attempt": block.corrected_codeword, "Data bits": block.data_bits}
                    for index, block in enumerate(decoded.blocks)
                ], hide_index=True)
        _positions("Remaining data errors (logical indices)", stats.remaining_data_error_positions,
                   stats.remaining_data_errors, stats.remaining_positions_truncated)
        _positions("New data errors (logical indices)", stats.newly_introduced_data_error_positions,
                   stats.newly_introduced_data_errors, stats.newly_introduced_positions_truncated)
        _positions("Parity errors (transmitted indices)", stats.parity_error_positions,
                   stats.parity_bit_errors, stats.parity_positions_truncated)


def _show_result(original, result: PipelineResult):
    st.header("Transmission results")
    seed = str(result.seed) if result.seed is not None else "Not used"
    st.caption(f"Eb/N0 {result.eb_n0_db:g} dB · Seed {seed} · Mode {result.direct.channel.noise_mode.replace('_', ' ')}")
    if isinstance(result.source, EncodedImage):
        size = f"Original RGB {original.nbytes:,} bytes · Payload {len(result.source.payload_bits):,} bits"
    else:
        size = f"UTF-8 {result.utf8_byte_count:,} bytes · Payload {len(result.source.encoded_bits):,} bits"
    st.caption(f"{size} · Frame {len(result.frame_bytes):,} bytes")
    if isinstance(result.source, EncodedImage):
        _image_diagnostics(
            result.source,
            getattr(result.clean, "output", None),
            result.image_quality.original_vs_clean if result.image_quality is not None else None,
        )
    else:
        _text_diagnostics(result.source)
    hamming_mode = st.session_state.get("hamming_mode", "7,4")
    _bitstream(result, hamming_mode)
    _reconstructions(original, result, hamming_mode)
    _measurements(result, hamming_mode)
    st.subheader("Inspect the signal path")
    _awgn_diagnostics(result)
    _hamming_diagnostics(result, st.session_state.get("hamming_mode", "7,4"))


def main():
    st.set_page_config(page_title="Information Theory Lab", layout="wide")
    _style()
    _input_form()
    if "simulation" in st.session_state:
        _show_result(*st.session_state.simulation)


if __name__ == "__main__":
    main()

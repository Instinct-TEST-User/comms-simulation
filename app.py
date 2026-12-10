"""Interactive dashboard for the source coding and channel simulator."""

from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from infotheory.frame import DEFAULT_MAX_FRAME_BYTES, DEFAULT_MAX_IMAGE_PIXELS
from infotheory.hamming import MODES as HAMMING_MODES
from infotheory.image_codec import EncodedImage
from infotheory.pipeline import DEFAULT_MAX_TEXT_BYTES, transmit_image, transmit_text
from infotheory.text_codec import decode_utf8

import theme as visual
from views import image_tab, text_tab

ALGORITHMS = {"Shannon-Fano": "shannon-fano", "Huffman": "huffman"}
DIAGNOSTIC_MAX = 4096
MAX_UPLOAD_IMAGE_PIXELS = 40_000_000
SAMPLE_TEXT = "information theory shows how a message survives a noisy channel"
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


def _channel_controls(prefix: str):
    """The channel settings, one set per tab."""
    scheme = st.selectbox("Hamming code", HAMMING_MODES, key=f"{prefix}_hamming",
                          help="The code the payload actually carries: (7,4) corrects one error "
                               "per block, (8,4) corrects one and detects two.")
    eb_n0 = st.number_input("Eb/N0 (dB)", value=8.0, step=0.5, key=f"{prefix}_ebn0",
                            help="Energy per logical frame bit divided by the noise spectral density.")
    zero_noise = st.checkbox("Zero-noise mode", key=f"{prefix}_zero")
    seed = st.text_input("Random seed", placeholder="Leave blank to generate a seed",
                         key=f"{prefix}_seed")
    limit = st.number_input("Diagnostic storage limit", 0, DIAGNOSTIC_MAX, 128, step=1,
                            key=f"{prefix}_limit",
                            help="Maximum positions, samples and Hamming records kept per list.")
    return scheme, eb_n0, zero_noise, seed, limit


def _options(scheme, eb_n0, zero_noise, seed, limit):
    return dict(eb_n0_db=eb_n0, zero_noise=zero_noise, seed=_seed(seed),
                diagnostic_limit=limit, hamming_diagnostic_limit=limit, use_frame=False,
                hamming_mode=scheme)


def _remember(mode: str, original, result, **extra):
    st.session_state["simulation"] = (original, result)
    st.session_state["simulation_mode"] = mode
    st.session_state.update(extra)


def _text_form() -> None:
    st.header("Configure a transmission")
    mode = st.radio("Input type", ("Typed text", "UTF-8 file"), horizontal=True, key="text_mode")
    st.caption(f"Limits · {DEFAULT_MAX_TEXT_BYTES // MIB} MiB per input · 2 MiB per source frame")
    with st.form("text_transmission"):
        source, channel = st.columns((3, 2), gap="large")
        with source:
            if mode == "Typed text":
                value = st.text_area("Message", value=SAMPLE_TEXT, height=170,
                                     placeholder="Type or paste a message.", key="text_message")
                st.caption(f"{len(value):,} characters · {len(value.encode('utf-8')):,} bytes in UTF-8")
            else:
                value = st.file_uploader("UTF-8 text file", type=["txt"], max_upload_size=16,
                                         key="text_file")
            algorithm = st.selectbox("Text algorithm", tuple(ALGORITHMS), key="text_algorithm")
        with channel:
            scheme, eb_n0, zero_noise, seed, limit = _channel_controls("text")
        submitted = st.form_submit_button("Run transmission", type="primary")
    if not submitted:
        return

    st.session_state.pop("simulation", None)
    try:
        with st.spinner("Encoding, transmitting and decoding…"):
            options = _options(scheme, eb_n0, zero_noise, seed, limit)
            original = value if mode == "Typed text" else load_text(_upload_data(value))
            result = transmit_text(original, ALGORITHMS[algorithm], **options)
        _remember("text", original, result, algorithm_used=ALGORITHMS[algorithm])
    except UnicodeDecodeError:
        st.warning("The uploaded text file is not valid UTF-8.")
    except UnicodeEncodeError:
        st.warning("The message contains a character that cannot be encoded as UTF-8.")
    except ValueError as error:
        st.warning(str(error))


def _image_form() -> None:
    st.header("Configure a transmission")
    st.caption(f"Limits · {DEFAULT_MAX_TEXT_BYTES // MIB} MiB per input · images are downscaled to "
               f"{DEFAULT_MAX_IMAGE_PIXELS:,} pixels · 2 MiB per source frame")
    with st.form("image_transmission"):
        source, channel = st.columns((3, 2), gap="large")
        with source:
            upload = st.file_uploader("PNG or JPEG image", type=["png", "jpg", "jpeg"],
                                      max_upload_size=16, key="image_file")
            quality = st.slider("Image quality", 1, 100, 50, key="image_quality")
        with channel:
            scheme, eb_n0, zero_noise, seed, limit = _channel_controls("image")
        submitted = st.form_submit_button("Run transmission", type="primary")
    if not submitted:
        return

    st.session_state.pop("simulation", None)
    try:
        with st.spinner("Compressing, transmitting and decoding…"):
            options = _options(scheme, eb_n0, zero_noise, seed, limit)
            data = _upload_data(upload)
            rgb, image_note = load_image_with_note(data)
            result = transmit_image(rgb, quality=quality, **options)
        _remember("image", rgb, result, image_note=image_note, image_quality_setting=quality,
                  image_upload_size=len(data))
    except UploadError as error:
        st.warning(str(error))
    except ValueError as error:
        st.warning(str(error))


def _result_header(result) -> None:
    seed = str(result.seed) if result.seed is not None else "Not used"
    st.caption(f"Eb/N0 {result.eb_n0_db:g} dB · Seed {seed} · Mode "
               f"{result.direct.channel.noise_mode.replace('_', ' ')}")


def main() -> None:
    st.set_page_config(page_title="Information Theory Lab", layout="wide")
    visual.apply()
    text_panel, image_panel = st.tabs(["Text", "Image"])

    with text_panel:
        _text_form()
        simulation = st.session_state.get("simulation")
        if simulation and st.session_state.get("simulation_mode") == "text":
            original, result = simulation
            st.header("Transmission results")
            _result_header(result)
            st.caption(f"{len(original):,} characters · {len(original.encode('utf-8')):,} UTF-8 "
                       f"bytes · {len(result.source.encoded_bits):,} bits after source coding")
            text_tab.render(original, result,
                            algorithm_key=st.session_state.get("algorithm_used", "shannon-fano"))

    with image_panel:
        _image_form()
        simulation = st.session_state.get("simulation")
        if simulation and st.session_state.get("simulation_mode") == "image":
            original, result = simulation
            st.header("Transmission results")
            _result_header(result)
            if st.session_state.get("image_note"):
                st.caption(st.session_state["image_note"])
            image_tab.render(original, result,
                             quality=st.session_state.get("image_quality_setting", 50),
                             upload_size=st.session_state.get("image_upload_size", 0))


if __name__ == "__main__":
    main()

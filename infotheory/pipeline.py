"""Run clean, uncoded, and Hamming-coded paths for one source frame."""

import json
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .awgn import DEFAULT_DIAGNOSTIC_LIMIT, AWGNResult, simulate_awgn
from .frame import (
    CRCError, CodecID, DEFAULT_MAX_FRAME_BYTES, DEFAULT_MAX_IMAGE_PIXELS,
    FrameError, SourceFrame, frame_bits_to_bytes, frame_bytes_to_bits, parse_frame,
    parse_frame_lenient, serialize_frame,
)
from .hamming import (
    DEFAULT_MODE, HammingDecoding, HammingInputError, block_width, decode_bits,
    decode_bits_without_correction, encode_bits,
)
from .image_codec import (
    EncodedImage, ImageDecodeError, _decode_image_frame, decode_image_frame_lenient, encode_image,
    image_quality,
)
from .prefix import PrefixDecodeError
from .text_codec import TextAlgorithm, TextEncoding, decode_text, decode_text_lenient, encode_text

DEFAULT_MAX_TEXT_BYTES = 16 * 1024 * 1024
DEFAULT_HAMMING_DIAGNOSTIC_LIMIT = 256

type Output = str | np.ndarray
type Quality = tuple[float, float]
type CorrectionStatus = Literal["no channel errors", "succeeded", "partially succeeded", "failed"]


@dataclass(frozen=True, slots=True)
class ReceptionResult:
    """Receiver evidence and decoded content, independent of sender data."""

    output: Output | None = None
    codec_id: CodecID | None = None
    framing_status: Literal["passed", "failed", "not_checked"] = "not_checked"
    crc_status: Literal["passed", "failed", "absent", "unavailable"] = "unavailable"
    source_status: Literal["decoded", "unverified", "failed", "not_attempted"] = "not_attempted"
    error: str | None = None
    warning: str | None = None
    assisted: bool = False
    hamming: HammingDecoding | None = None


@dataclass(frozen=True, slots=True)
class CorrectionStatistics:
    """Ground truth with ascending zero-based error positions.

    Remaining and newly introduced positions index logical frame bits.
    Parity positions index the full transmitted Hamming stream. Use divmod
    with 7 to obtain the zero-based codeword index and offset within it.
    """

    status: CorrectionStatus
    data_errors_before: int
    frame_ber_before: float
    corrected_data_bits: int
    remaining_data_errors: int
    newly_introduced_data_errors: int
    parity_bit_errors: int
    detected_uncorrectable_blocks: int = 0
    blocks_with_one_error: int = 0
    blocks_with_multiple_errors: int = 0
    remaining_data_error_positions: tuple[int, ...] = ()
    newly_introduced_data_error_positions: tuple[int, ...] = ()
    parity_error_positions: tuple[int, ...] = ()
    one_error_block_numbers: tuple[int, ...] = ()
    multiple_error_block_numbers: tuple[int, ...] = ()

    @property
    def remaining_positions_truncated(self) -> bool:
        return len(self.remaining_data_error_positions) < self.remaining_data_errors

    @property
    def newly_introduced_positions_truncated(self) -> bool:
        return len(self.newly_introduced_data_error_positions) < self.newly_introduced_data_errors

    @property
    def parity_positions_truncated(self) -> bool:
        return len(self.parity_error_positions) < self.parity_bit_errors


@dataclass(frozen=True, slots=True)
class BranchResult:
    """Reception and ground truth, with zero-based logical frame error positions.

    Raw positions in channel.error_positions index the transmitted stream
    (Hamming codewords for the coded branch).
    """

    channel: AWGNResult
    reception: ReceptionResult
    frame_bit_errors: int
    frame_ber: float
    frame_error_positions: tuple[int, ...] = ()

    @property
    def frame_error_positions_truncated(self) -> bool:
        return len(self.frame_error_positions) < self.frame_bit_errors

    @property
    def raw_error_positions_truncated(self) -> bool:
        return len(self.channel.error_positions) < self.channel.error_count


@dataclass(frozen=True, slots=True)
class ImageQualityMeasurements:
    """Each available comparison contains (RGB MSE, PSNR in dB)."""

    original_vs_clean: Quality | None
    clean_vs_direct: Quality | None
    original_vs_direct: Quality | None
    clean_vs_corrected: Quality | None
    original_vs_corrected: Quality | None


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Source diagnostics and independent outcomes of the three paths."""

    source: TextEncoding | EncodedImage
    frame_bytes: bytes
    frame_bit_count: int
    eb_n0_db: float
    seed: int | None
    clean: ReceptionResult
    direct: BranchResult
    coded: BranchResult
    correction: CorrectionStatistics
    image_quality: ImageQualityMeasurements | None = None
    utf8_byte_count: int | None = None
    hamming_mode: str = DEFAULT_MODE

    @property
    def hamming_rate(self) -> str:
        """The code rate as the dashboard prints it."""
        return "4/7" if self.hamming_mode == "7,4" else "1/2"


def _assisted_frame(data: bytes, reference: SourceFrame | None) -> tuple[SourceFrame, str] | None:
    """Rebuild a frame from the sender's layout when the header is unreadable.

    Used only by the dashboard's damage preview. It is an evaluator-side
    illustration, not something the receiver could do on its own, so the caller
    labels the result as assisted.
    """
    if reference is None:
        return None
    try:
        metadata_size = len(json.dumps(reference.metadata, ensure_ascii=False,
                                       separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError):
        return None
    payload_start = 16 + metadata_size
    payload_end = len(data) - 4  # the default frame carries a CRC-32
    if payload_end <= payload_start:
        return None
    payload = frame_bytes_to_bits(data[payload_start:payload_end])
    note = ("The frame header could not be recovered, so the sender's layout and "
            "codebook were used to show what arrived.")
    return SourceFrame(reference.codec_id, reference.metadata, payload, "failed"), note


def _preview_damaged_frame(
    data: bytes, error: FrameError, *, max_frame_bytes: int, max_image_pixels: int,
    reference: SourceFrame | None = None,
) -> ReceptionResult:
    """Best-effort preview of a frame that failed its magic, format or CRC checks.

    The assignment's point is to see what the noise did, so a rejected frame is
    still decoded as far as its damaged bytes allow. The output is always marked
    unverified: it is never presented as a corrected or trusted reconstruction.
    """
    failure = ReceptionResult(framing_status="failed", crc_status=error.crc_status, error=str(error))
    try:
        lenient = parse_frame_lenient(data, max_frame_bytes=max_frame_bytes,
                                     max_image_pixels=max_image_pixels)
        frame, notes = lenient.frame, list(lenient.warnings)
        used_assisted = False
    except FrameError:
        assisted = _assisted_frame(data, reference)
        if assisted is None:
            return failure
        frame, note = assisted
        notes = [note]
        used_assisted = True
    try:
        if frame.codec_id == CodecID.IMAGE:
            output, note = decode_image_frame_lenient(frame)
        else:
            output, note = decode_text_lenient(frame.payload_bits, dict(frame.metadata["codebook"]),
                                              frame.metadata["symbol_count"])
    except (KeyError, TypeError, ValueError, PrefixDecodeError, ImageDecodeError):
        return failure
    if note:
        notes.append(note)
    warning = "Unverified preview of a damaged frame: " + " ".join(notes)
    return replace(failure, codec_id=frame.codec_id, source_status="unverified",
                   output=output, warning=warning, assisted=used_assisted)


def _decode_frame(
    data: bytes, *, max_frame_bytes: int, max_image_pixels: int,
    reference: SourceFrame | None = None,
) -> ReceptionResult:
    try:
        frame = parse_frame(data, max_frame_bytes=max_frame_bytes, max_image_pixels=max_image_pixels)
    except FrameError as error:
        return _preview_damaged_frame(data, error, max_frame_bytes=max_frame_bytes,
                                      max_image_pixels=max_image_pixels, reference=reference)

    result = ReceptionResult(codec_id=frame.codec_id, framing_status="passed", crc_status=frame.crc_status)
    try:
        if frame.codec_id == CodecID.IMAGE:
            output = _decode_image_frame(frame).rgb
        else:
            output = decode_text(frame.payload_bits, dict(frame.metadata["codebook"]),
                                 frame.metadata["symbol_count"])
    except (PrefixDecodeError, ImageDecodeError) as error:
        return replace(result, source_status="failed", error=str(error))
    return replace(result, source_status="decoded", output=output)


def receive_bits(
    bits: str, *, coded: bool = False, hamming_mode: str = DEFAULT_MODE,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    hamming_diagnostic_limit: int = DEFAULT_HAMMING_DIAGNOSTIC_LIMIT,
    reference: SourceFrame | None = None,
) -> ReceptionResult:
    """Receive one synchronized burst using its bits, mode, and local limits."""
    if type(max_frame_bytes) is not int or max_frame_bytes < 1:
        raise ValueError("Frame byte limit must be a positive integer.")
    if type(max_image_pixels) is not int or max_image_pixels < 1:
        raise ValueError("Image pixel limit must be a positive integer.")
    if type(hamming_diagnostic_limit) is not int or hamming_diagnostic_limit < 0:
        raise ValueError("Hamming diagnostic limit must be a nonnegative integer.")

    hamming = None
    width = block_width(hamming_mode)
    if coded:
        if not isinstance(bits, str) or len(bits) % (2 * width):
            return ReceptionResult(
                error=f"Coded burst must contain {2 * width} bits per frame byte.")
        frame_byte_count = len(bits) // (2 * width)
        if frame_byte_count > max_frame_bytes:
            return ReceptionResult(error=f"Coded burst exceeds the frame limit of {max_frame_bytes} bytes.")
        try:
            hamming = decode_bits(bits, 8 * frame_byte_count, hamming_mode,
                                  max_diagnostic_blocks=hamming_diagnostic_limit)
        except HammingInputError as error:
            return ReceptionResult(error=str(error))
        bits = hamming.data_bits

    try:
        data = frame_bits_to_bytes(bits, max_frame_bytes=max_frame_bytes)
    except FrameError as error:
        return ReceptionResult(framing_status="failed", crc_status=error.crc_status,
                               error=str(error), hamming=hamming)
    result = _decode_frame(data, max_frame_bytes=max_frame_bytes,
                           max_image_pixels=max_image_pixels, reference=reference)
    return replace(result, hamming=hamming)


def _bit_array(bits: str) -> np.ndarray:
    return np.frombuffer(bits.encode("ascii"), dtype=np.uint8) == ord("1")


def _measure_correction(
    original: str, transmitted: str, channel: AWGNResult, recovered: str, diagnostic_limit: int,
    hamming_mode: str = DEFAULT_MODE, detected_uncorrectable_blocks: int = 0,
) -> CorrectionStatistics:
    received = channel.received_bits
    width = block_width(hamming_mode)
    n = len(original)
    if (len(received) % width or len(transmitted) != len(received) or len(recovered) != n
            or len(received) // width != (n + 3) // 4):
        raise ValueError("Original, transmitted, received and recovered bit lengths are inconsistent.")
    blocks = len(received) // width
    sent_cw = _bit_array(transmitted).reshape(blocks, width)
    got_cw = _bit_array(received).reshape(blocks, width)
    orig = _bit_array(original)
    rec = _bit_array(recovered)

    # Data offsets d1..d4 are 2, 4, 5, 6; the final codeword's padding is cut by [:n].
    rx_data = got_cw[:, [2, 4, 5, 6]].reshape(-1)[:n]
    parity_cols = [0, 1, 3] if width == 7 else [0, 1, 3, 7]
    parity_wrong = np.zeros((blocks, width), dtype=bool)
    parity_wrong[:, parity_cols] = got_cw[:, parity_cols] != sent_cw[:, parity_cols]

    wrong_before = rx_data != orig
    wrong_after = rec != orig
    fixed = wrong_before & ~wrong_after
    introduced = wrong_after & ~wrong_before

    # How many channel errors each codeword actually carried. This is the
    # sender's ground truth, so the dashboard can separate the blocks a code
    # can repair from the blocks it can only detect.
    per_block_errors = (got_cw != sent_cw).sum(axis=1)
    one_error_blocks = np.flatnonzero(per_block_errors == 1)
    multiple_error_blocks = np.flatnonzero(per_block_errors > 1)

    def first(mask: np.ndarray) -> tuple[int, ...]:
        return tuple(int(i) for i in np.flatnonzero(mask)[:diagnostic_limit])


    before = int(wrong_before.sum())
    remaining = int(wrong_after.sum())
    corrected = int(fixed.sum())

    if channel.error_count == 0:
        status = "no channel errors"
    elif remaining == 0:
        status = "succeeded"
    elif corrected:
        status = "partially succeeded"
    else:
        status = "failed"

    return CorrectionStatistics(
        status, before, before / n if n else 0.0, corrected, remaining,
        int(introduced.sum()), int(parity_wrong.sum()), detected_uncorrectable_blocks,
        len(one_error_blocks), len(multiple_error_blocks),
        first(wrong_after), first(introduced), first(parity_wrong.reshape(-1)),
        tuple(int(index) + 1 for index in one_error_blocks[:diagnostic_limit]),
        tuple(int(index) + 1 for index in multiple_error_blocks[:diagnostic_limit]),
    )

def _quality(reference: Output | None, received: Output | None) -> Quality | None:
    if isinstance(reference, np.ndarray) and isinstance(received, np.ndarray) and reference.shape == received.shape:
        return image_quality(reference, received)
    return None


def _source_bits(source: TextEncoding | EncodedImage) -> str:
    return source.encoded_bits if isinstance(source, TextEncoding) else source.payload_bits


def _decode_source_bits(
    bits: str, source: TextEncoding | EncodedImage, *, max_image_pixels: int,
) -> ReceptionResult:
    """Decode received payload bits with the tables the receiver is assumed to hold.

    This is the plain flow of the assignment diagram: source coding, channel,
    decoding, with no frame around the payload. The receiver still needs the
    codebook and the image tables (and the symbol count), so they come from the
    source coding stage instead of travelling inside the transmission.
    """
    if isinstance(source, EncodedImage):
        codec = CodecID.IMAGE

    else:
        codec = _CODEC_BY_ALGORITHM[source.algorithm]
    base = ReceptionResult(codec_id=codec, framing_status="not_checked", crc_status="absent")
    try:
        if isinstance(source, EncodedImage):
            frame = SourceFrame(CodecID.IMAGE, source.metadata, bits, "absent")
            output, note = decode_image_frame_lenient(frame)
        else:
            output, note = decode_text_lenient(bits, dict(source.codebook), source.symbol_count)
    except (KeyError, IndexError, TypeError, ValueError, PrefixDecodeError, ImageDecodeError) as error:
        return replace(base, source_status="failed", error=str(error))
    return replace(base, source_status="unverified" if note else "decoded",
                   output=output, warning=note)

def _transmit(
    source: TextEncoding | EncodedImage, frame_bytes: bytes, *,
    eb_n0_db: float, seed: int | None, zero_noise: bool,
    diagnostic_limit: int, hamming_diagnostic_limit: int,
    max_frame_bytes: int, max_image_pixels: int, use_frame: bool = True,
    hamming_mode: str = DEFAULT_MODE,
) -> PipelineResult:
    if type(diagnostic_limit) is not int or diagnostic_limit < 0:
        raise ValueError("Channel diagnostic limit must be a nonnegative integer.")

    receiver_limits = dict(max_frame_bytes=max_frame_bytes, max_image_pixels=max_image_pixels)
    if use_frame:
        try:
            reference = parse_frame(frame_bytes, **receiver_limits)
        except FrameError:
            reference = None
        clean = _decode_frame(frame_bytes, **receiver_limits)
        frame_bits = frame_bytes_to_bits(frame_bytes, max_frame_bytes=max_frame_bytes)

    else:
        # Plain diagram flow: the encoded bitstream goes straight to the Hamming encoder.
        reference = None
        frame_bits = _source_bits(source)
        clean = _decode_source_bits(frame_bits, source, max_image_pixels=max_image_pixels)
    frame_bit_count = len(frame_bits)
    if frame_bit_count == 0:
        raise ValueError("Nothing to transmit: the encoded bitstream is empty.")

    # One transmission: one Hamming encoding, one AWGN pass, and the same
    # received bits feed both receivers.
    coded_bits = encode_bits(frame_bits, hamming_mode).encoded_bits
    channel = simulate_awgn(
        coded_bits, eb_n0_db, rate=frame_bit_count / len(coded_bits), seed=seed,
        branch_id=0, zero_noise=zero_noise, diagnostic_limit=diagnostic_limit,
    )
    received_bits = channel.received_bits

    # Branch (a): Hamming decoding with syndrome correction.
    if use_frame:
        coded_reception = receive_bits(received_bits, coded=True, hamming_mode=hamming_mode,
                                       reference=reference,
                                       hamming_diagnostic_limit=hamming_diagnostic_limit,
                                       **receiver_limits)
        hamming = coded_reception.hamming
    else:
        hamming = decode_bits(received_bits, frame_bit_count, hamming_mode,
                              max_diagnostic_blocks=hamming_diagnostic_limit)
        coded_reception = replace(
            _decode_source_bits(hamming.data_bits, source, max_image_pixels=max_image_pixels),
            hamming=hamming)
    if hamming is None:
        raise RuntimeError(

            "Hamming decoding was not performed: " + (coded_reception.error or "unknown error"))
    correction = _measure_correction(
        frame_bits, coded_bits, channel, hamming.data_bits, diagnostic_limit,
        hamming_mode, hamming.detected_uncorrectable_blocks,
    )
    coded = BranchResult(channel, coded_reception, correction.remaining_data_errors,
                         correction.remaining_data_errors / frame_bit_count,
                         correction.remaining_data_error_positions)

    # Branch (b): the same received bits, data positions read as they arrived.
    direct_bits = decode_bits_without_correction(received_bits, frame_bit_count, hamming_mode)
    direct_wrong = _bit_array(frame_bits) != _bit_array(direct_bits)
    direct_error_count = int(direct_wrong.sum())
    direct_positions = tuple(int(i) for i in np.flatnonzero(direct_wrong)[:diagnostic_limit])
    if use_frame:
        direct_reception = receive_bits(direct_bits, reference=reference, **receiver_limits)
    else:
        direct_reception = _decode_source_bits(direct_bits, source, max_image_pixels=max_image_pixels)
    direct = BranchResult(channel, direct_reception, direct_error_count,
                          direct_error_count / frame_bit_count, direct_positions)

    quality = None
    if isinstance(source, EncodedImage):
        original = source.original_rgb
        quality = ImageQualityMeasurements(
            _quality(original, clean.output),
            _quality(clean.output, direct.reception.output), _quality(original, direct.reception.output),
            _quality(clean.output, coded.reception.output), _quality(original, coded.reception.output),
        )
    return PipelineResult(source, frame_bytes, frame_bit_count, eb_n0_db, channel.seed,
                          clean, direct, coded, correction, image_quality=quality,
                          hamming_mode=hamming_mode)

_CODEC_BY_ALGORITHM = {
    "shannon-fano": CodecID.SHANNON_FANO,
    "huffman": CodecID.HUFFMAN,
}


def transmit_text(
    text: str, algorithm: TextAlgorithm, *, eb_n0_db: float = 0.0,
    seed: int | None = None, zero_noise: bool = False,
    diagnostic_limit: int = DEFAULT_DIAGNOSTIC_LIMIT,
    hamming_diagnostic_limit: int = DEFAULT_HAMMING_DIAGNOSTIC_LIMIT,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_text_bytes: int = DEFAULT_MAX_TEXT_BYTES,
    use_frame: bool = True,
    hamming_mode: str = DEFAULT_MODE,
) -> PipelineResult:
    """Source-code Unicode text and run the three reception paths.

    diagnostic_limit bounds each stored error-position and waveform sequence.
    hamming_diagnostic_limit independently bounds retained block records.
    """
    if not isinstance(text, str):
        raise ValueError("Text must be a Unicode string.")
    if type(max_text_bytes) is not int or max_text_bytes < 1:
        raise ValueError("Text byte limit must be a positive integer.")
    if len(text) > max_text_bytes:
        raise ValueError(f"Text exceeds the UTF-8 limit of {max_text_bytes} bytes.")
    utf8_bytes = len(text.encode("utf-8"))
    if utf8_bytes > max_text_bytes:
        raise ValueError(f"Text exceeds the UTF-8 limit of {max_text_bytes} bytes.")

    source = encode_text(text, algorithm)
    codec = _CODEC_BY_ALGORITHM[source.algorithm]
    metadata = {"symbol_count": source.symbol_count, "codebook": list(source.codebook.items())}
    data = serialize_frame(codec, metadata, source.encoded_bits, max_frame_bytes=max_frame_bytes)
    result = _transmit(source, data, eb_n0_db=eb_n0_db, seed=seed, zero_noise=zero_noise,
                       diagnostic_limit=diagnostic_limit, hamming_diagnostic_limit=hamming_diagnostic_limit,
                       max_frame_bytes=max_frame_bytes, max_image_pixels=DEFAULT_MAX_IMAGE_PIXELS,
                       use_frame=use_frame, hamming_mode=hamming_mode)
    return replace(result, utf8_byte_count=utf8_bytes)


def transmit_image(
    rgb: np.ndarray, quality: int = 50, *, eb_n0_db: float = 0.0,
    seed: int | None = None, zero_noise: bool = False,
    diagnostic_limit: int = DEFAULT_DIAGNOSTIC_LIMIT,
    hamming_diagnostic_limit: int = DEFAULT_HAMMING_DIAGNOSTIC_LIMIT,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    use_frame: bool = True,
    hamming_mode: str = DEFAULT_MODE,
) -> PipelineResult:
    """Source-code an RGB array and measure source and reception distortion.

    Diagnostic limits have the same meaning as in transmit_text.
    """
    source = encode_image(rgb, quality, max_frame_bytes=max_frame_bytes, max_image_pixels=max_image_pixels)
    return _transmit(source, source.frame_bytes, eb_n0_db=eb_n0_db, seed=seed, zero_noise=zero_noise,
                     diagnostic_limit=diagnostic_limit, hamming_diagnostic_limit=hamming_diagnostic_limit,
                     max_frame_bytes=max_frame_bytes, max_image_pixels=max_image_pixels,
                     use_frame=use_frame, hamming_mode=hamming_mode)

"""Version 1 source frames with big-endian fields and MSB-first payload bits.

Text metadata uses ``symbol_count`` and ``codebook`` pairs [character, word].
Image metadata uses ``width``, ``height``, ``quantization_tables`` (Y and shared
Cb/Cr, in that order), and ``codebook`` pairs [[run_count, coefficient], word].
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from struct import Struct
from typing import Literal
from zlib import crc32

from .prefix import DEFAULT_PREFIX_LIMITS, PrefixDecodeError, PrefixLimits, validate_prefix_codebook_limits

MAGIC = b"ITF1"
VERSION = 1
MAGIC_V2 = b"ITF2"
VERSION_V2 = 2
_FORMATS = {(MAGIC, VERSION), (MAGIC_V2, VERSION_V2)}
DEFAULT_MAX_FRAME_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 2_000_000

_HEADER = Struct(">4sBBBBII")
_CRC = Struct(">I")
_CRC_FLAG = 1
_UINT32_MAX = (1 << 32) - 1
_BYTE_BITS = tuple(f"{value:08b}" for value in range(256))
# DC is sum(samples) / 8, within [-1024, 1016] for 8-bit level-shifted samples.
# AC bases have zero sum and unit norm. Centering the interval at zero gives
# a sample norm of at most 8 * 127.5 = 1020. Quantization cannot increase it.
_MIN_COEFFICIENT = -1024
_MAX_COEFFICIENT = 1020


class CodecID(IntEnum):
    SHANNON_FANO = 1
    HUFFMAN = 2
    IMAGE = 3


class FrameError(ValueError):
    """A format or bounds violation, with the CRC outcome if known."""

    crc_status: Literal["unavailable", "passed", "failed", "absent"] = "unavailable"


class CRCError(FrameError):
    """The received CRC-32 differs from the checksum of the received body."""

    crc_status = "failed"


@dataclass(frozen=True, slots=True)
class SourceFrame:
    """Validated receiver inputs and the status of the optional checksum."""

    codec_id: CodecID
    metadata: dict[str, object]
    payload_bits: str
    crc_status: Literal["passed", "absent", "failed"]


def _byte_count(bit_length: int) -> int:
    return (bit_length + 7) // 8


def pack_payload_bits(bits: str) -> bytes:
    """Pack MSB first and fill unused low bits of the final byte with zeros."""
    if not isinstance(bits, str) or set(bits) - {"0", "1"}:
        raise FrameError("Bits must be a string containing only 0 and 1.")
    padding = -len(bits) % 8
    padded = bits + "0" * padding
    return bytes(int(padded[start:start + 8], 2) for start in range(0, len(padded), 8))


def unpack_payload_bits(packed: bytes, bit_length: int) -> str:
    """Return exactly bit_length bits, rejecting excess bytes or nonzero padding."""
    if type(bit_length) is not int or bit_length < 0:
        raise FrameError("Payload bit length must be a nonnegative integer.")
    if not isinstance(packed, bytes) or len(packed) != _byte_count(bit_length):
        raise FrameError("Packed payload size does not match its bit length.")
    padding = -bit_length % 8
    if padding and packed[-1] & ((1 << padding) - 1):
        raise FrameError("Payload padding bits must be zero.")
    return _expand_bytes(packed)[:bit_length]


def _expand_bytes(data: bytes) -> str:
    return "".join(_BYTE_BITS[value] for value in data)


def frame_bytes_to_bits(data: bytes, *, max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES) -> str:
    """Expand a bounded frame to a string of eight MSB-first bits per byte."""
    _check_limit(max_frame_bytes, "Frame byte limit")
    if not isinstance(data, bytes):
        raise FrameError("Frame data must be bytes.")
    _check_frame_size(len(data), max_frame_bytes)
    return _expand_bytes(data)


def frame_bits_to_bytes(bits: str, *, max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES) -> bytes:
    """Pack a whole-byte bit string within the frame byte limit, without padding."""
    _check_limit(max_frame_bytes, "Frame byte limit")
    if not isinstance(bits, str) or len(bits) % 8:
        raise FrameError("Frame bits must be a string with a whole number of bytes.")
    _check_frame_size(len(bits) // 8, max_frame_bytes)
    return pack_payload_bits(bits)


def _codec_id(value: int) -> CodecID:
    if type(value) is int or isinstance(value, CodecID):
        try:
            return CodecID(value)
        except ValueError as error:
            raise FrameError("Unknown codec ID.") from error
    raise FrameError("Unknown codec ID.")


def _check_limit(value: int, label: str) -> None:
    if type(value) is not int or value <= 0:
        raise FrameError(f"{label} must be a positive integer.")


def _check_frame_size(size: int, limit: int) -> None:
    if size > limit:
        raise FrameError(f"Frame exceeds the configured limit of {limit} bytes.")


def _text_symbol(value: object) -> str:
    if not isinstance(value, str) or len(value) != 1 or 0xD800 <= ord(value) <= 0xDFFF:
        raise FrameError("A text codebook symbol must be one Unicode scalar value.")
    return value


def _run_symbol(value: object) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise FrameError("An image codebook symbol must be a run pair.")
    count, coefficient = value
    if type(count) is not int or not 1 <= count <= 64:
        raise FrameError("Run pairs require a count from 1 to 64.")
    if type(coefficient) is not int or not _MIN_COEFFICIENT <= coefficient <= _MAX_COEFFICIENT:
        raise FrameError(f"Image coefficient must be an integer from {_MIN_COEFFICIENT} to {_MAX_COEFFICIENT}.")
    return count, coefficient


def _validate_codebook[Symbol](
    entries: object,
    read_symbol: Callable[[object], Symbol],
    payload_length: int,
    limits: PrefixLimits,
) -> int:
    if not isinstance(entries, (list, tuple)):
        raise FrameError("Metadata codebook must be a sequence of symbol/codeword pairs.")
    if not entries and payload_length:
        raise FrameError("A nonempty payload requires a codebook.")
    if len(entries) > payload_length:
        raise FrameError("Metadata codebook has more entries than payload bits.")
    try:
        limits.check_symbol_count(len(entries))
    except PrefixDecodeError as error:
        raise FrameError(str(error)) from error

    codebook: dict[Symbol, str] = {}
    for entry in entries:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise FrameError("Each codebook entry must be a symbol/codeword pair.")
        value, word = entry
        symbol = read_symbol(value)
        if symbol in codebook:
            raise FrameError("Duplicate symbol in metadata codebook.")
        if not isinstance(word, str) or not 0 < len(word) <= payload_length or set(word) - {"0", "1"}:
            raise FrameError("Codewords must be nonempty binary strings no longer than the payload.")
        codebook[symbol] = word

    try:
        validate_prefix_codebook_limits(codebook, limits=limits)
    except PrefixDecodeError as error:
        raise FrameError(str(error)) from error

    if len(codebook) == 1 and next(iter(codebook.values())) != "0":
        raise FrameError("A singleton codebook must use codeword 0.")
    # Shared prefixes are adjacent after sorting. Checking them here avoids
    # building a decoding tree from potentially corrupted metadata.
    previous = None
    for word in sorted(codebook.values()):
        if previous is not None and word.startswith(previous):
            raise FrameError("Metadata codewords must be unique and prefix-free.")
        previous = word
    return len(codebook)


def _valid_quantization_table(value: object) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 8 and all(
        isinstance(row, (list, tuple)) and len(row) == 8
        and all(type(entry) is int and 1 <= entry <= 255 for entry in row)
        for row in value
    )


def _dc_size_symbol(value: object) -> int:
    """Version 2 DC symbol: the JPEG size category of the difference."""
    if type(value) is not int or not 0 <= value <= 11:
        raise FrameError("A version 2 DC symbol must be a size category from 0 to 11.")
    return value


def _ac_symbol(value: object) -> tuple[int, int]:
    """Version 2 AC symbol: (zero run, size category)."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise FrameError("A version 2 AC symbol must be a run/size pair.")
    run, size = value
    if type(run) is not int or not 0 <= run <= 15:
        raise FrameError("An AC symbol requires a zero run from 0 to 15.")
    if type(size) is not int or not 0 <= size <= 10:
        raise FrameError("An AC symbol requires a size category from 0 to 10.")
    return run, size


def _validate_metadata(
    codec: CodecID,
    metadata: object,
    payload_length: int,
    max_image_pixels: int,
    prefix_limits: PrefixLimits,
    version: int = VERSION,
) -> None:
    if not isinstance(metadata, dict):
        raise FrameError("Frame metadata must be a JSON object.")

    if codec == CodecID.IMAGE:
        if version == VERSION:
            if metadata.keys() != {"width", "height", "quantization_tables", "codebook"}:
                raise FrameError("Image metadata requires width, height, quantization_tables and codebook.")
        else:
            if metadata.keys() != {"width", "height", "quantization_tables", "dc_predictor",
                                   "dc_codebook", "ac_codebook"}:
                raise FrameError("Version 2 image metadata requires width, height, quantization_tables, "
                                 "dc_predictor, dc_codebook and ac_codebook.")
            if metadata["dc_predictor"] not in ("prev", "above"):
                raise FrameError("dc_predictor must be prev or above.")
        width, height = metadata["width"], metadata["height"]
        _check_limit(width, "Image width")
        _check_limit(height, "Image height")
        if width * height > max_image_pixels:
            raise FrameError(f"Image exceeds the configured limit of {max_image_pixels} pixels.")
        tables = metadata["quantization_tables"]
        if (
            not isinstance(tables, (list, tuple)) or len(tables) != 2
            or not all(_valid_quantization_table(table) for table in tables)
        ):
            raise FrameError("Image metadata requires two 8x8 quantization tables with values from 1 to 255.")
        if payload_length == 0:
            raise FrameError("Image payload must not be empty.")
        if version == VERSION:
            _validate_codebook(metadata["codebook"], _run_symbol, payload_length, prefix_limits)
        else:
            _validate_codebook(metadata["dc_codebook"], _dc_size_symbol, payload_length, prefix_limits)
            _validate_codebook(metadata["ac_codebook"], _ac_symbol, payload_length, prefix_limits)
            if (0, 0) not in {tuple(entry[0]) for entry in metadata["ac_codebook"]}:
                raise FrameError("A version 2 AC codebook requires the end-of-block symbol (0, 0).")
        return

    if metadata.keys() != {"symbol_count", "codebook"}:
        raise FrameError("Text metadata requires symbol_count and codebook.")
    count = metadata["symbol_count"]
    if type(count) is not int or not 0 <= count <= payload_length:
        raise FrameError("Text symbol count must be a nonnegative integer within the payload bit length.")
    if count == 0 and payload_length:
        raise FrameError("Empty text must have an empty payload.")
    if _validate_codebook(metadata["codebook"], _text_symbol, payload_length, prefix_limits) > count:
        raise FrameError("Text codebook has more entries than the symbol count.")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise FrameError("Duplicate key in JSON metadata.")
    return result


def _metadata_integer(token: str) -> int:
    # json.loads supplies a syntactically valid integer token. int() may
    # still reject it if it exceeds Python's configured digit limit.
    try:
        return int(token)
    except ValueError as error:
        raise FrameError("Frame metadata must be valid UTF-8 JSON.") from error


def _read_metadata(data: bytes) -> object:
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object, parse_int=_metadata_integer)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise FrameError("Frame metadata must be valid UTF-8 JSON.") from error


def serialize_frame(
    codec_id: int,
    metadata: dict[str, object],
    payload_bits: str,
    *,
    version: int = VERSION,
    include_crc: bool = True,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    prefix_limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> bytes:
    """Validate and serialize codec metadata and payload. CRC-32 is on by default."""
    codec = _codec_id(codec_id)
    _check_limit(max_frame_bytes, "Frame byte limit")
    _check_limit(max_image_pixels, "Image pixel limit")
    if not isinstance(payload_bits, str):
        raise FrameError("Payload bits must be a string containing only 0 and 1.")
    if type(include_crc) is not bool:
        raise FrameError("include_crc must be a boolean.")
    payload_length = len(payload_bits)
    if payload_length > _UINT32_MAX:
        raise FrameError("Payload bit length does not fit in the header.")
    magic = {VERSION: MAGIC, VERSION_V2: MAGIC_V2}.get(version)
    if magic is None:
        raise FrameError("Unsupported frame version.")
    base_size = _HEADER.size + _byte_count(payload_length) + (_CRC.size if include_crc else 0)
    _check_frame_size(base_size, max_frame_bytes)
    _validate_metadata(codec, metadata, payload_length, max_image_pixels, prefix_limits, version)
    try:
        metadata_bytes = json.dumps(
            metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as error:
        raise FrameError("Metadata cannot be serialized as UTF-8 JSON.") from error
    if len(metadata_bytes) > _UINT32_MAX:
        raise FrameError("Metadata byte length does not fit in the header.")
    _check_frame_size(base_size + len(metadata_bytes), max_frame_bytes)

    flags = _CRC_FLAG if include_crc else 0
    header = _HEADER.pack(magic, version, codec, flags, 0, len(metadata_bytes), payload_length)
    body = header + metadata_bytes + pack_payload_bits(payload_bits)
    return body + _CRC.pack(crc32(body)) if include_crc else body


def parse_frame(
    data: bytes,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    prefix_limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> SourceFrame:
    """Check one complete frame and recover its metadata and exact payload bits."""
    _check_limit(max_frame_bytes, "Frame byte limit")
    _check_limit(max_image_pixels, "Image pixel limit")
    if not isinstance(data, bytes):
        raise FrameError("Frame data must be bytes.")
    _check_frame_size(len(data), max_frame_bytes)
    if len(data) < _HEADER.size:
        raise FrameError("Truncated frame header.")

    magic, version, raw_codec, flags, reserved, metadata_size, payload_length = _HEADER.unpack_from(data)
    if magic not in (MAGIC, MAGIC_V2):
        raise FrameError("Invalid frame magic.")
    if (magic, version) not in _FORMATS:
        raise FrameError("Unsupported frame version.")
    codec = _codec_id(raw_codec)
    if flags & ~_CRC_FLAG or reserved != 0:
        raise FrameError("Invalid frame flags or reserved byte.")
    has_crc = bool(flags & _CRC_FLAG)
    payload_start = _HEADER.size + metadata_size
    payload_end = payload_start + _byte_count(payload_length)
    expected_size = payload_end + (_CRC.size if has_crc else 0)
    _check_frame_size(expected_size, max_frame_bytes)
    if len(data) != expected_size:
        raise FrameError("Frame length does not match its header (truncated or extra bytes).")

    if has_crc and _CRC.unpack_from(data, payload_end)[0] != crc32(data[:payload_end]):
        raise CRCError("Frame CRC-32 mismatch.")
    crc_status = "passed" if has_crc else "absent"
    try:
        metadata = _read_metadata(data[_HEADER.size:payload_start])
        _validate_metadata(codec, metadata, payload_length, max_image_pixels, prefix_limits, version)
        payload = unpack_payload_bits(data[payload_start:payload_end], payload_length)
    except FrameError as error:
        error.crc_status = crc_status
        raise
    return SourceFrame(codec, metadata, payload, crc_status)


@dataclass(frozen=True, slots=True)
class LenientFrame:
    """A frame recovered from damaged bytes, with every tolerated defect listed."""

    frame: SourceFrame
    warnings: tuple[str, ...]


def _infer_codec(metadata: dict[str, object]) -> CodecID:
    """Guess the codec from metadata alone when the codec ID byte is damaged."""
    if "width" in metadata or "height" in metadata:
        return CodecID.IMAGE
    if "symbol_count" in metadata:
        # Shannon-Fano and Huffman metadata are identical, and decoding needs
        # only the received codebook, so the exact text codec does not matter.
        return CodecID.HUFFMAN
    raise FrameError("Frame metadata does not describe a known codec.")


def _scan_layout(data: bytes) -> tuple[int, int] | None:
    """Find the metadata JSON start and use the rest of the bytes as the payload."""
    if data[_HEADER.size:_HEADER.size + 2] != b"{\"":
        return None
    try:
        text = data[_HEADER.size:].decode("utf-8", "ignore")
        _, end = json.JSONDecoder().raw_decode(text)
        metadata_size = len(text[:end].encode("utf-8"))
    except (json.JSONDecodeError, RecursionError):
        return None
    payload_start = _HEADER.size + metadata_size
    payload_bytes = len(data) - payload_start - _CRC.size
    if payload_bytes < 0:
        return None
    return metadata_size, payload_bytes * 8


def parse_frame_lenient(
    data: bytes,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS,
    prefix_limits: PrefixLimits = DEFAULT_PREFIX_LIMITS,
) -> LenientFrame:
    """Recover metadata and payload from a frame that failed its checks.

    This exists only so the dashboard can show the damage a noisy channel did.
    The recovered frame is never treated as valid: callers must present its
    output as unverified. Raises FrameError when the bytes cannot be read at all.
    """
    _check_limit(max_frame_bytes, "Frame byte limit")
    _check_limit(max_image_pixels, "Image pixel limit")
    if not isinstance(data, bytes):
        raise FrameError("Frame data must be bytes.")
    _check_frame_size(len(data), max_frame_bytes)
    if len(data) < _HEADER.size:
        raise FrameError("Truncated frame header.")

    magic, version, raw_codec, flags, reserved, metadata_size, payload_length = _HEADER.unpack_from(data)
    warnings = []
    if magic not in (MAGIC, MAGIC_V2):
        warnings.append("The frame magic bytes are damaged.")
    if (magic, version) not in _FORMATS:
        warnings.append(f"The frame version byte reads {version}, not 1 or 2.")
    if flags & ~_CRC_FLAG:
        warnings.append("The frame flag bits are damaged.")
    if reserved != 0:
        warnings.append("The frame reserved byte is damaged.")
    try:
        declared_codec = _codec_id(raw_codec)
    except FrameError:
        declared_codec = None
        warnings.append("The frame codec ID is damaged.")

    has_crc_flag = bool(flags & _CRC_FLAG)
    layouts = [(metadata_size, payload_length, has_crc_flag, False),
               (metadata_size, payload_length, not has_crc_flag, False)]
    scanned = _scan_layout(data)
    if scanned is not None:
        layouts.append((*scanned, True, True))

    for size, length, has_crc, from_scan in layouts:
        payload_start = _HEADER.size + size
        payload_end = payload_start + _byte_count(length)
        expected_size = payload_end + (_CRC.size if has_crc else 0)
        if payload_start > len(data) or expected_size != len(data):
            continue
        metadata = None
        for candidate in ((version,) if version in (VERSION, VERSION_V2) else (VERSION, VERSION_V2)):
            try:
                metadata = _read_metadata(data[_HEADER.size:payload_start])
                codec = declared_codec
                if codec is None:
                    codec = _infer_codec(metadata)
                _validate_metadata(codec, metadata, length, max_image_pixels, prefix_limits, candidate)
                break
            except FrameError:
                metadata = None
        if metadata is None:
            continue
        if from_scan:
            warnings.append("The header sizes are damaged, so the layout was found by scanning.")
        if has_crc and _CRC.unpack_from(data, payload_end)[0] == crc32(data[:payload_end]):
            warnings.append("The frame CRC-32 happens to match the damaged body.")
        payload = _expand_bytes(data[payload_start:payload_end])[:length]
        crc_status = "failed" if has_crc else "absent"
        return LenientFrame(SourceFrame(codec, metadata, payload, crc_status), tuple(warnings))

    raise FrameError("The damaged frame cannot be interpreted.")

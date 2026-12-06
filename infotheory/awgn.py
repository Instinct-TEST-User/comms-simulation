"""Unit-energy BPSK over a real AWGN channel.

The SNR input is Eb/N0 in dB per logical frame bit. A rate R of F/N
converts it to noise variance 1/(2*R*10**(Eb/N0_dB/10)) per symbol.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from math import exp, isfinite, log, sqrt
from numbers import Real
from typing import Literal

import numpy as np

DEFAULT_DIAGNOSTIC_LIMIT = 4096
_BATCH_SIZE = 65_536
_MAX_BRANCH_ID = (1 << 32) - 1
_LOG_10_PER_DB = log(10.0) / 10.0


@dataclass(frozen=True, slots=True)
class AWGNResult:
    """Hard decisions, raw BER, and bounded diagnostics in transmission order.

    Error positions are zero-based. Counts cover the entire transmission.
    An empty transmission has no defined BER.
    Noise standard deviation describes the model, or is zero in zero-noise
    mode. Injected samples can have a different empirical standard deviation.
    """

    received_bits: str
    transmitted_bit_count: int
    error_count: int
    ber: float | None
    error_positions: tuple[int, ...]
    transmitted_symbols: tuple[float, ...]
    noise_samples: tuple[float, ...]
    noisy_symbols: tuple[float, ...]
    noise_stddev: float
    eb_n0_db: float
    rate: float
    seed: int | None
    branch_id: int
    noise_mode: Literal["gaussian", "zero_noise", "injected"]


def _validate_bits(bits: str) -> None:
    if not isinstance(bits, str) or set(bits) - {"0", "1"}:
        raise ValueError("Bits must be a string containing only 0 and 1.")


def _finite_real(value: Real, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number.")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be a finite real number.") from error
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite real number.")
    return number


def _validate_conditions(eb_n0_db: float, rate: float) -> tuple[float, float]:
    eb_n0_db = _finite_real(eb_n0_db, "Eb/N0 (dB)")
    rate = _finite_real(rate, "Effective rate")
    if not 0.0 < rate <= 1.0:
        raise ValueError("Effective rate must be greater than 0 and at most 1.")
    return eb_n0_db, rate


def _noise_stddev(eb_n0_db: float, rate: float) -> float:
    # Combine the factors in log space before exponentiating the variance.
    log_variance = -log(2.0) - log(rate) - eb_n0_db * _LOG_10_PER_DB
    try:
        variance = exp(log_variance)
    except OverflowError as error:
        raise ValueError("Eb/N0 and rate produce an unrepresentable noise variance.") from error
    if variance <= 0.0 or not isfinite(variance):
        raise ValueError("Eb/N0 and rate produce an unrepresentable noise variance.")
    return sqrt(variance)


def noise_standard_deviation(eb_n0_db: float, *, rate: float = 1.0) -> float:
    """Return model sigma for Eb/N0 per logical bit and effective rate F/N."""
    return _noise_stddev(*_validate_conditions(eb_n0_db, rate))


def _modulate(bits: str) -> np.ndarray:
    values = np.frombuffer(bits.encode("ascii"), dtype=np.uint8)
    return np.where(values == ord("0"), 1.0, -1.0)


def bpsk_modulate(bits: str) -> tuple[float, ...]:
    """Map 0 to +1 and 1 to -1, preserving transmission order."""
    _validate_bits(bits)
    return tuple(_modulate(bits).tolist())


def _bit_string(decisions: np.ndarray) -> str:
    ascii_bytes = decisions.astype(np.uint8)
    ascii_bytes += ord("0")
    return ascii_bytes.tobytes().decode("ascii")


def _sample_array(samples: Iterable[float], label: str) -> np.ndarray:
    return np.fromiter((_finite_real(value, label) for value in samples), dtype=np.float64)


def _sample_iterator(samples: Iterable[float], label: str) -> Iterator[float]:
    if isinstance(samples, (str, bytes)):
        raise ValueError(f"{label} must be an iterable of finite real numbers.")
    try:
        return iter(samples)
    except TypeError as error:
        raise ValueError(f"{label} must be an iterable of finite real numbers.") from error


def bpsk_demodulate(symbols: Iterable[float]) -> str:
    """Decide 1 for negative symbols and 0 for nonnegative symbols, including zero."""
    samples = _sample_iterator(symbols, "Received symbols")
    return _bit_string(_sample_array(samples, "Received symbol") < 0)


def simulate_awgn(
    bits: str,
    eb_n0_db: float,
    *,
    rate: float = 1.0,
    seed: int | None = None,
    branch_id: int = 0,
    zero_noise: bool = False,
    noise_samples: Iterable[float] | None = None,
    diagnostic_limit: int | None = DEFAULT_DIAGNOSTIC_LIMIT,
) -> AWGNResult:
    """Transmit a bit stream at target Eb/N0 per logical frame bit.

    A run seed and unsigned 32-bit branch ID select a reproducible NumPy random
    stream. In Gaussian mode an omitted seed is generated and returned for replay.
    An injected iterable supplies one additive sample per symbol for tests.
    The diagnostic limit caps the prefix of waveform samples and the first
    error positions independently. Use None to retain them all.
    """
    _validate_bits(bits)
    eb_n0_db, rate = _validate_conditions(eb_n0_db, rate)
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("Seed must be a nonnegative integer.")
    if type(branch_id) is not int or not 0 <= branch_id <= _MAX_BRANCH_ID:
        raise ValueError(f"Branch ID must be an unsigned 32-bit integer (0 through {_MAX_BRANCH_ID}).")
    if type(zero_noise) is not bool:
        raise ValueError("zero_noise must be a boolean.")
    if diagnostic_limit is not None and (type(diagnostic_limit) is not int or diagnostic_limit < 0):
        raise ValueError("Diagnostic limit must be a nonnegative integer or None.")
    if zero_noise and noise_samples is not None:
        raise ValueError("Cannot inject samples in zero-noise mode.")

    injected = None
    rng = None
    sigma = 0.0 if zero_noise else _noise_stddev(eb_n0_db, rate)
    mode: Literal["gaussian", "zero_noise", "injected"]
    if zero_noise:
        mode = "zero_noise"
    elif noise_samples is not None:
        injected = _sample_iterator(noise_samples, "Injected samples")
        mode = "injected"
    else:
        mode = "gaussian"
        if seed is None:
            seed = np.random.SeedSequence().entropy
        seed_sequence = np.random.SeedSequence(seed, spawn_key=(branch_id,))
        rng = np.random.Generator(np.random.PCG64(seed_sequence))

    bit_count = len(bits)
    limit = bit_count if diagnostic_limit is None else diagnostic_limit
    error_positions = []
    transmitted_trace = []
    noise_trace = []
    noisy_trace = []
    received_chunks = []
    errors = 0
    for start in range(0, bit_count, _BATCH_SIZE):
        transmitted = _modulate(bits[start:start + _BATCH_SIZE])
        size = len(transmitted)
        if rng is not None:
            noise = rng.normal(0.0, sigma, size)
        elif injected is not None:
            noise = _sample_array(islice(injected, size), "Injected noise sample")
            if len(noise) != size:
                raise ValueError("Expected one injected noise sample per transmitted symbol.")
        else:
            noise = np.zeros(size)

        noisy = transmitted + noise
        decisions = noisy < 0
        mismatches = decisions != (transmitted < 0)
        errors += int(np.count_nonzero(mismatches))
        received_chunks.append(_bit_string(decisions))

        if start < limit:
            kept = slice(0, limit - start)
            transmitted_trace.extend(transmitted[kept].tolist())
            noise_trace.extend(noise[kept].tolist())
            noisy_trace.extend(noisy[kept].tolist())
        if len(error_positions) < limit:
            positions = np.flatnonzero(mismatches)[:limit - len(error_positions)]
            error_positions.extend((positions + start).tolist())

    sentinel = object()
    if injected is not None and next(injected, sentinel) is not sentinel:
        raise ValueError("Expected one injected noise sample per transmitted symbol.")
    return AWGNResult(
        received_bits="".join(received_chunks),
        transmitted_bit_count=bit_count,
        error_count=errors,
        ber=errors / bit_count if bit_count else None,
        error_positions=tuple(error_positions),
        transmitted_symbols=tuple(transmitted_trace),
        noise_samples=tuple(noise_trace),
        noisy_symbols=tuple(noisy_trace),
        noise_stddev=sigma,
        eb_n0_db=eb_n0_db,
        rate=rate,
        seed=seed,
        branch_id=branch_id,
        noise_mode=mode,
    )

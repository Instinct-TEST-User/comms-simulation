"""Deterministic checks for BPSK and the AWGN channel."""

from math import erfc, sqrt
from statistics import fmean, pvariance
import unittest

import numpy as np

from infotheory.awgn import (
    bpsk_demodulate,
    bpsk_modulate,
    noise_standard_deviation,
    simulate_awgn,
)
from infotheory.hamming import decode_bits, encode_bits


class BpskTests(unittest.TestCase):
    def test_mapping_order_and_round_trip(self):
        symbols = bpsk_modulate("010011")
        self.assertEqual(symbols, (1.0, -1.0, 1.0, 1.0, -1.0, -1.0))
        self.assertEqual(bpsk_demodulate(symbols), "010011")

    def test_hard_decision_threshold_including_both_signed_zeros(self):
        self.assertEqual(bpsk_demodulate(iter((-2, 0.0, -0.0, 0.25, -0.01))), "10001")

    def test_rejects_invalid_bits_and_decision_samples(self):
        for bits in ("10x", "01\n", "0\u0661", b"01", None):
            with self.subTest(bits=bits):
                with self.assertRaisesRegex(ValueError, "only 0 and 1"):
                    bpsk_modulate(bits)
                with self.assertRaisesRegex(ValueError, "only 0 and 1"):
                    simulate_awgn(bits, 3)
        for value in (float("inf"), float("nan"), True, "1", 1j):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite real"):
                bpsk_demodulate([value])
        with self.assertRaisesRegex(ValueError, "iterable"):
            bpsk_demodulate(np.array(0.0))


class AwgnTests(unittest.TestCase):
    def test_noise_scale_uses_eb_n0_per_logical_bit(self):
        self.assertAlmostEqual(noise_standard_deviation(0), sqrt(0.5))
        self.assertAlmostEqual(noise_standard_deviation(10), sqrt(0.05))
        self.assertAlmostEqual(noise_standard_deviation(-10), sqrt(5))
        self.assertAlmostEqual(noise_standard_deviation(0, rate=4 / 7), sqrt(7 / 8))
        self.assertAlmostEqual(noise_standard_deviation(4000, rate=1e-100), sqrt(0.5) * 1e-150, places=160)

    def test_zero_noise_preserves_all_bits_and_intermediate_symbols(self):
        bits = "00110100"
        result = simulate_awgn(bits, -20, rate=4 / 7, zero_noise=True)
        self.assertEqual(result.received_bits, bits)
        self.assertEqual(result.transmitted_bit_count, len(bits))
        self.assertEqual(result.error_count, 0)
        self.assertEqual(result.ber, 0.0)
        self.assertEqual(result.error_positions, ())
        self.assertEqual(result.noise_samples, (0.0,) * len(bits))
        self.assertEqual(result.noisy_symbols, bpsk_modulate(bits))
        self.assertEqual(result.transmitted_symbols, result.noisy_symbols)
        self.assertEqual(result.noise_stddev, 0.0)
        self.assertEqual(result.noise_mode, "zero_noise")
        self.assertEqual(result.eb_n0_db, -20.0)
        self.assertEqual(result.rate, 4 / 7)

    def test_injected_samples_produce_exact_positions_and_ber(self):
        noise = (-1.0, 1.0, -1.25, 0.75)
        result = simulate_awgn("0101", 0, noise_samples=iter(noise))
        self.assertEqual(result.transmitted_symbols, (1.0, -1.0, 1.0, -1.0))
        self.assertEqual(result.noise_samples, noise)
        self.assertEqual(result.noisy_symbols, (0.0, 0.0, -0.25, -0.25))
        self.assertEqual(result.received_bits, "0011")
        self.assertEqual(result.transmitted_bit_count, 4)
        self.assertEqual(result.error_positions, (1, 2))
        self.assertEqual(result.error_count, 2)
        self.assertEqual(result.ber, 0.5)
        self.assertEqual(result.noise_mode, "injected")

    def test_seed_and_branch_reproduce_the_entire_result(self):
        bits = "0011" * 128
        first = simulate_awgn(bits, -3, seed=74, branch_id=1)
        self.assertEqual(first, simulate_awgn(bits, -3, seed=74, branch_id=1))
        self.assertNotEqual(first.noise_samples, simulate_awgn(bits, -3, seed=75, branch_id=1).noise_samples)
        self.assertNotEqual(first.noise_samples, simulate_awgn(bits, -3, seed=74, branch_id=0).noise_samples)
        self.assertEqual((first.seed, first.branch_id, first.noise_mode), (74, 1, "gaussian"))

    def test_automatic_seed_can_be_replayed(self):
        first = simulate_awgn("1001", 2, branch_id=6)
        self.assertIsInstance(first.seed, int)
        self.assertEqual(first, simulate_awgn("1001", 2, seed=first.seed, branch_id=6))

    def test_accepts_unsigned_32_bit_branch_ids_with_the_same_rng_mapping(self):
        for branch_id in (0, 1, 2**32 - 1):
            with self.subTest(branch_id=branch_id):
                result = simulate_awgn("0101", 0, seed=74, branch_id=branch_id)
                seed_sequence = np.random.SeedSequence(74, spawn_key=(branch_id,))
                generator = np.random.Generator(np.random.PCG64(seed_sequence))
                expected_noise = tuple(generator.normal(0.0, result.noise_stddev, 4))
                self.assertEqual(result.branch_id, branch_id)
                self.assertEqual(result.noise_samples, expected_noise)

    def test_rejects_out_of_range_and_invalid_branch_ids(self):
        for branch_id in (-1, 2**32, True, 1.0, "1", None):
            with self.subTest(branch_id=branch_id):
                with self.assertRaisesRegex(ValueError, "unsigned 32-bit integer"):
                    simulate_awgn("01", 0, seed=74, branch_id=branch_id)

    def test_same_seed_replays_for_standard_and_maximum_branch_ids(self):
        for branch_id in (0, 1, 2**32 - 1):
            with self.subTest(branch_id=branch_id):
                first = simulate_awgn("01001011", -3, seed=74, branch_id=branch_id)
                replay = simulate_awgn("01001011", -3, seed=74, branch_id=branch_id)
                self.assertEqual(first, replay)

    def test_empty_transmission(self):
        self.assertEqual(bpsk_modulate(""), ())
        self.assertEqual(bpsk_demodulate([]), "")
        for mode in ({}, {"zero_noise": True}, {"noise_samples": []}):
            with self.subTest(mode=mode):
                result = simulate_awgn("", 0, seed=7, **mode)
                self.assertEqual(result.received_bits, "")
                self.assertEqual(result.transmitted_bit_count, 0)
                self.assertEqual(result.error_count, 0)
                self.assertIsNone(result.ber)
                self.assertEqual(result.error_positions, ())
                self.assertEqual(result.transmitted_symbols, ())
                self.assertEqual(result.noise_samples, ())
                self.assertEqual(result.noisy_symbols, ())

    def test_rejects_invalid_snr_rate_and_unrepresentable_variance(self):
        for snr in (float("nan"), float("inf"), float("-inf"), "2", True, 2j, 10**500):
            with self.subTest(snr=snr), self.assertRaisesRegex(ValueError, "Eb/N0"):
                simulate_awgn("0", snr)
        for rate in (0, -0.5, 2, float("nan"), float("inf"), False, "1"):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "Effective rate"):
                simulate_awgn("0", 1, rate=rate)
        for snr in (-10000, 10000):
            with self.subTest(snr=snr), self.assertRaisesRegex(ValueError, "unrepresentable noise variance"):
                simulate_awgn("0", snr)

    def test_rejects_invalid_seed_branch_and_mode_options(self):
        for field in ("seed", "branch_id", "diagnostic_limit"):
            for value in (-1, 1.5, True):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    simulate_awgn("0", 0, **{field: value})
        with self.assertRaisesRegex(ValueError, "zero_noise must be a boolean"):
            simulate_awgn("0", 0, zero_noise=1)
        with self.assertRaisesRegex(ValueError, "Cannot inject"):
            simulate_awgn("0", 0, zero_noise=True, noise_samples=[0])

    def test_rejects_injected_samples_with_the_wrong_length_or_type(self):
        for samples in ([0], [0, 0, 0]):
            with self.subTest(samples=samples), self.assertRaisesRegex(ValueError, "one injected noise sample"):
                simulate_awgn("01", 2, noise_samples=samples)
        for samples in ([0, float("nan")], [0, float("inf")], "01", 1, np.array(0.0)):
            with self.subTest(samples=samples), self.assertRaisesRegex(ValueError, "finite real"):
                simulate_awgn("01", 2, noise_samples=samples)
        with self.assertRaisesRegex(ValueError, "one injected noise sample"):
            simulate_awgn("", 2, noise_samples=[0])

    def test_seeded_gaussian_variance_for_both_rates_and_uncoded_theoretical_ber(self):
        bits = "01" * 40_000
        eb_n0_db = 1.0
        gamma = 10 ** (eb_n0_db / 10)
        for rate in (1.0, 4 / 7):
            with self.subTest(rate=rate):
                result = simulate_awgn(bits, eb_n0_db, rate=rate, seed=2307, diagnostic_limit=None)
                expected_variance = 1 / (2 * rate * gamma)
                self.assertAlmostEqual(result.noise_stddev**2, expected_variance)
                self.assertAlmostEqual(fmean(result.noise_samples), 0.0, delta=0.015)
                self.assertAlmostEqual(pvariance(result.noise_samples), expected_variance, delta=0.02)
                self.assertGreater(len(set(result.noise_samples)), 0.99 * len(bits))
                if rate == 1:
                    self.assertAlmostEqual(result.ber, erfc(sqrt(gamma)) / 2, delta=0.006)

    def test_higher_snr_and_lower_rate_have_the_expected_effect(self):
        bits = "01" * 3000
        low = simulate_awgn(bits, -4, seed=91)
        high = simulate_awgn(bits, 4, seed=91)
        coded = simulate_awgn(bits, 4, rate=4 / 7, seed=91)
        self.assertGreater(low.noise_stddev, high.noise_stddev)
        self.assertGreater(low.error_count, high.error_count)
        self.assertGreater(coded.noise_stddev, high.noise_stddev)
        self.assertGreater(coded.error_count, high.error_count)

    def test_diagnostic_limit_preserves_full_counts_and_offsets_across_batches(self):
        length = 65_540
        error_positions = (0, 65_535, 65_536, length - 1)
        for limit in (0, 3, None):
            with self.subTest(limit=limit):
                injected = (-2 if index in error_positions else 0 for index in range(length))
                result = simulate_awgn("0" * length, 0, noise_samples=injected, diagnostic_limit=limit)
                self.assertEqual(result.transmitted_bit_count, length)
                self.assertEqual(result.error_count, 4)
                self.assertEqual(result.ber, 4 / length)
                self.assertEqual(result.error_positions, error_positions[:limit])
                self.assertEqual(len(result.noisy_symbols), length if limit is None else limit)
                self.assertEqual(tuple(i for i, bit in enumerate(result.received_bits) if bit == "1"), error_positions)

    def test_transmits_hamming_codewords_with_one_noise_induced_error_per_block(self):
        original = "01101001"
        encoded = encode_bits(original)
        samples = [0.0] * len(encoded.encoded_bits)
        for index in (2, 11):
            samples[index] = -2.0 if encoded.encoded_bits[index] == "0" else 2.0
        channel = simulate_awgn(encoded.encoded_bits, 5, rate=4 / 7, noise_samples=samples)
        self.assertEqual(channel.error_positions, (2, 11))
        self.assertEqual(channel.transmitted_bit_count, 14)
        self.assertAlmostEqual(channel.noise_stddev**2, 1 / (2 * (4 / 7) * 10**0.5))
        decoded = decode_bits(channel.received_bits, encoded.original_bit_length)
        self.assertEqual(decoded.indicated_block_count, 2)
        self.assertEqual(decoded.data_bits, original)

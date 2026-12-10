#!/usr/bin/env python3
"""Amplitude-normalized handcrafted descriptors for modulation experiments.

V3 does not replace the published 17-feature baseline. It is a separately
versioned candidate designed to reduce sensitivity to DC offset and absolute
capture amplitude while adding established AMC feature families: higher-order
moments, circular phase statistics, instantaneous frequency, and spectral
shape. External evidence must decide whether it is retained.
"""

from __future__ import annotations

import numpy as np


def _standardized_moments(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = values - np.mean(values, axis=1, keepdims=True)
    scale = np.std(values, axis=1) + 1e-12
    skew = np.mean(centered ** 3, axis=1) / scale ** 3
    kurtosis = np.mean(centered ** 4, axis=1) / scale ** 4 - 3.0
    return skew, kurtosis


class SignalFeatureExtractorV3:
    """Extract 49 amplitude-normalized statistical features from complex IQ."""

    feature_names = [
        "amp_mean", "amp_std", "amp_skew", "amp_excess_kurtosis",
        "amp_p10", "amp_p25", "amp_p50", "amp_p75", "amp_p90",
        "amp_crest", "amp_fraction_below_0p5", "amp_fraction_above_1p5",
        *[f"phase_circular_moment_{order}" for order in range(1, 9)],
        "phase_histogram_entropy",
        "inst_freq_mean", "inst_freq_std", "inst_freq_skew",
        "inst_freq_excess_kurtosis", "inst_freq_p10", "inst_freq_p50",
        "inst_freq_p90", "inst_freq_abs_mean",
        "complex_moment_2_abs", "complex_moment_4_abs", "complex_moment_6_abs",
        "complex_moment_8_abs", "cumulant_c40_abs", "cumulant_c42_abs",
        "iq_correlation",
        "spectrum_entropy", "spectrum_flatness", "spectrum_crest",
        "spectrum_centroid", "spectrum_spread", "spectrum_skew",
        "spectrum_excess_kurtosis", "spectrum_rolloff_10_90_width",
        "spectrum_occupied_ratio_6db", "spectrum_occupied_ratio_10db",
        "amplitude_spectrum_entropy", "amplitude_spectrum_peak_to_mean",
        "amplitude_spectrum_peak_index",
    ]

    def extract_features(self, samples: np.ndarray) -> np.ndarray:
        return self.extract_features_batch(np.asarray(samples)[None, :])[0]

    @classmethod
    def extract_features_batch(cls, samples: np.ndarray) -> np.ndarray:
        values = np.asarray(samples, dtype=np.complex64)
        if values.ndim != 2 or values.shape[1] < 32:
            raise ValueError("expected a 2-D array with at least 32 IQ samples per row")
        eps = 1e-12
        centered = values - np.mean(values, axis=1, keepdims=True)
        rms = np.sqrt(np.mean(np.abs(centered) ** 2, axis=1, keepdims=True)) + eps
        z = centered / rms
        amplitude = np.abs(z)

        amp_skew, amp_kurtosis = _standardized_moments(amplitude)
        amp_percentiles = np.percentile(amplitude, [10, 25, 50, 75, 90], axis=1).T
        features = [
            np.mean(amplitude, axis=1), np.std(amplitude, axis=1),
            amp_skew, amp_kurtosis,
            *[amp_percentiles[:, index] for index in range(5)],
            np.max(amplitude, axis=1) / (np.sqrt(np.mean(amplitude ** 2, axis=1)) + eps),
            np.mean(amplitude < 0.5, axis=1), np.mean(amplitude > 1.5, axis=1),
        ]

        phase = np.angle(z)
        for order in range(1, 9):
            features.append(np.abs(np.mean(np.exp(1j * order * phase), axis=1)))
        phase_bins = np.linspace(-np.pi, np.pi, 33)
        phase_entropy = []
        for row in phase:
            counts = np.histogram(row, bins=phase_bins)[0].astype(float)
            probabilities = counts / np.sum(counts)
            probabilities = probabilities[probabilities > 0]
            phase_entropy.append(-np.sum(probabilities * np.log(probabilities)) / np.log(32))
        features.append(np.asarray(phase_entropy))

        inst_freq = np.angle(z[:, 1:] * np.conj(z[:, :-1])) / np.pi
        freq_skew, freq_kurtosis = _standardized_moments(inst_freq)
        freq_percentiles = np.percentile(inst_freq, [10, 50, 90], axis=1).T
        features.extend(
            [
                np.mean(inst_freq, axis=1), np.std(inst_freq, axis=1),
                freq_skew, freq_kurtosis,
                freq_percentiles[:, 0], freq_percentiles[:, 1], freq_percentiles[:, 2],
                np.mean(np.abs(inst_freq), axis=1),
            ]
        )

        m2 = np.mean(z ** 2, axis=1)
        m4 = np.mean(z ** 4, axis=1)
        m6 = np.mean(z ** 6, axis=1)
        m8 = np.mean(z ** 8, axis=1)
        c40 = m4 - 3.0 * m2 ** 2
        c42 = np.mean(np.abs(z) ** 4, axis=1) - np.abs(m2) ** 2 - 2.0
        i_std = np.std(z.real, axis=1) + eps
        q_std = np.std(z.imag, axis=1) + eps
        iq_corr = np.mean((z.real - np.mean(z.real, axis=1, keepdims=True)) * (z.imag - np.mean(z.imag, axis=1, keepdims=True)), axis=1) / (i_std * q_std)
        features.extend([np.abs(m2), np.abs(m4), np.abs(m6), np.abs(m8), np.abs(c40), np.abs(c42), iq_corr])

        spectrum = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2
        spectrum_probability = spectrum / (np.sum(spectrum, axis=1, keepdims=True) + eps)
        log_probability = np.where(spectrum_probability > 0, np.log(spectrum_probability + eps), 0)
        spectrum_entropy = -np.sum(spectrum_probability * log_probability, axis=1) / np.log(z.shape[1])
        spectrum_flatness = np.exp(np.mean(np.log(spectrum + eps), axis=1)) / (np.mean(spectrum, axis=1) + eps)
        spectrum_crest = np.max(spectrum, axis=1) / (np.mean(spectrum, axis=1) + eps)
        axis = np.fft.fftshift(np.fft.fftfreq(z.shape[1]))
        centroid = np.sum(spectrum_probability * axis[None, :], axis=1)
        delta = axis[None, :] - centroid[:, None]
        spread = np.sqrt(np.sum(spectrum_probability * delta ** 2, axis=1) + eps)
        spectral_skew = np.sum(spectrum_probability * delta ** 3, axis=1) / spread ** 3
        spectral_kurtosis = np.sum(spectrum_probability * delta ** 4, axis=1) / spread ** 4 - 3.0
        cumulative = np.cumsum(spectrum_probability, axis=1)
        low_idx = np.argmax(cumulative >= 0.10, axis=1)
        high_idx = np.argmax(cumulative >= 0.90, axis=1)
        rolloff_width = (high_idx - low_idx) / z.shape[1]
        peak = np.max(spectrum, axis=1, keepdims=True)
        features.extend(
            [
                spectrum_entropy, spectrum_flatness, spectrum_crest,
                centroid, spread, spectral_skew, spectral_kurtosis, rolloff_width,
                np.mean(spectrum >= peak * 0.25, axis=1),
                np.mean(spectrum >= peak * 0.10, axis=1),
            ]
        )

        amplitude_ac = amplitude - np.mean(amplitude, axis=1, keepdims=True)
        amp_spectrum = np.abs(np.fft.fft(amplitude_ac, axis=1)) ** 2
        amp_probability = amp_spectrum / (np.sum(amp_spectrum, axis=1, keepdims=True) + eps)
        amp_entropy = -np.sum(amp_probability * np.log(amp_probability + eps), axis=1) / np.log(z.shape[1])
        amplitude_peak_index = np.argmax(amp_spectrum, axis=1)
        amplitude_peak_offset = np.minimum(amplitude_peak_index, z.shape[1] - amplitude_peak_index) / z.shape[1]
        features.extend(
            [
                amp_entropy,
                np.max(amp_spectrum, axis=1) / (np.mean(amp_spectrum, axis=1) + eps),
                amplitude_peak_offset,
            ]
        )

        result = np.column_stack(features).astype(np.float64)
        if result.shape[1] != len(cls.feature_names):
            raise AssertionError(f"feature count mismatch: {result.shape[1]} vs {len(cls.feature_names)}")
        return result

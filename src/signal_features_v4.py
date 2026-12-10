#!/usr/bin/env python3
"""Short-time aggregation features for the QEX V4 candidate.

The extractor divides each IQ window into four contiguous segments, computes
the normalized V3 descriptors in each segment, and returns their mean and
standard deviation. It deliberately excludes center frequency, timestamp,
gain setting, and absolute amplitude.
"""

from __future__ import annotations

import numpy as np

from src.signal_features_v3 import SignalFeatureExtractorV3


class SignalFeatureExtractorV4:
    """Extract 98 short-time, amplitude-normalized descriptors."""

    feature_names = (
        [f"segment_mean__{name}" for name in SignalFeatureExtractorV3.feature_names]
        + [f"segment_std__{name}" for name in SignalFeatureExtractorV3.feature_names]
    )

    def extract_features(self, samples: np.ndarray) -> np.ndarray:
        return self.extract_features_batch(np.asarray(samples)[None, :])[0]

    @classmethod
    def extract_features_batch(cls, samples: np.ndarray) -> np.ndarray:
        values = np.asarray(samples, dtype=np.complex128)
        if values.ndim != 2 or values.shape[1] < 128:
            raise ValueError("expected a 2-D array with at least 128 IQ samples per row")
        segments = np.array_split(values, 4, axis=1)
        if any(segment.shape[1] < 32 for segment in segments):
            raise ValueError("each short-time segment must contain at least 32 IQ samples")
        normalized_segments = []
        for segment in segments:
            centered = segment - np.mean(segment, axis=1, keepdims=True)
            rms = np.sqrt(np.mean(np.abs(centered) ** 2, axis=1, keepdims=True)) + 1e-12
            normalized_segments.append(centered / rms)
        per_segment = np.stack(
            [SignalFeatureExtractorV3.extract_features_batch(segment) for segment in normalized_segments],
            axis=1,
        )
        result = np.column_stack(
            [np.mean(per_segment, axis=1), np.std(per_segment, axis=1)]
        ).astype(np.float64)
        if result.shape[1] != len(cls.feature_names):
            raise AssertionError(f"feature count mismatch: {result.shape[1]} vs {len(cls.feature_names)}")
        if not np.all(np.isfinite(result)):
            raise ValueError("non-finite short-time feature value")
        return result

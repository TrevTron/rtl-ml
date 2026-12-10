import numpy as np
import pytest

from src.signal_features_v4 import SignalFeatureExtractorV4


def test_v4_shape_finite_and_scalar_batch_agreement():
    rng = np.random.default_rng(42)
    samples = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    scalar = SignalFeatureExtractorV4().extract_features(samples)
    batch = SignalFeatureExtractorV4.extract_features_batch(samples[None, :])[0]
    assert scalar.shape == (98,)
    assert np.all(np.isfinite(scalar))
    np.testing.assert_allclose(scalar, batch)


def test_v4_invariant_to_dc_offset_and_nonzero_amplitude_scale():
    rng = np.random.default_rng(7)
    samples = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    reference = SignalFeatureExtractorV4().extract_features(samples)
    transformed = SignalFeatureExtractorV4().extract_features(3.5 * samples + (9 + 4j))
    np.testing.assert_allclose(reference, transformed, rtol=2e-4, atol=2e-4)


def test_v4_rejects_too_short_windows():
    with pytest.raises(ValueError):
        SignalFeatureExtractorV4.extract_features_batch(np.ones((1, 127), dtype=np.complex64))

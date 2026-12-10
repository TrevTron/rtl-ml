import numpy as np

from src.signal_features_v3 import SignalFeatureExtractorV3


def test_v3_feature_count_and_finiteness():
    rng = np.random.default_rng(41)
    samples = rng.normal(size=4096) + 1j * rng.normal(size=4096)
    values = SignalFeatureExtractorV3().extract_features(samples)
    assert values.shape == (49,)
    assert len(SignalFeatureExtractorV3.feature_names) == 49
    assert np.all(np.isfinite(values))


def test_v3_features_are_dc_and_amplitude_invariant():
    rng = np.random.default_rng(43)
    samples = rng.normal(size=4096) + 1j * rng.normal(size=4096)
    extractor = SignalFeatureExtractorV3()
    baseline = extractor.extract_features(samples)
    transformed = extractor.extract_features(samples * 2.75 + (0.33 - 0.19j))
    assert np.allclose(baseline, transformed, rtol=2e-4, atol=2e-5)


def test_v3_batch_matches_scalar():
    rng = np.random.default_rng(47)
    samples = rng.normal(size=(3, 1024)) + 1j * rng.normal(size=(3, 1024))
    batch = SignalFeatureExtractorV3.extract_features_batch(samples)
    scalar = np.vstack([SignalFeatureExtractorV3().extract_features(row) for row in samples])
    assert np.allclose(batch, scalar)

import importlib.util
from pathlib import Path

import numpy as np

from src.signal_features import SignalFeatureExtractor


def load_training_module():
    path = Path(__file__).parents[1] / "src" / "train_validated.py"
    spec = importlib.util.spec_from_file_location("published_train_validated", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def deterministic_signal(length=4096, sample_rate=1.024e6):
    n = np.arange(length)
    tone = np.exp(2j * np.pi * 37_500 * n / sample_rate)
    modulation = 1.0 + 0.2 * np.sin(2 * np.pi * 1_200 * n / sample_rate)
    return (tone * modulation).astype(np.complex64)


def test_feature_contract_is_17_unique_finite_values():
    extractor = SignalFeatureExtractor()
    features = extractor.extract_features(deterministic_signal())
    assert len(extractor.feature_names) == 17
    assert len(set(extractor.feature_names)) == 17
    assert features.shape == (17,)
    assert np.isfinite(features).all()


def test_published_training_copy_matches_canonical_extractor():
    samples = deterministic_signal()
    canonical = SignalFeatureExtractor().extract_features(samples)
    training = load_training_module().SignalFeatureExtractor().extract_features(samples)
    np.testing.assert_allclose(canonical, training, rtol=0, atol=0)


def test_center_frequency_is_not_an_explicit_extractor_argument():
    samples = deterministic_signal()
    extractor = SignalFeatureExtractor()
    original = extractor.extract_features(samples)
    extractor.sample_rate = 2.048e6
    changed_metadata_only = extractor.extract_features(samples)
    np.testing.assert_array_equal(original, changed_metadata_only)

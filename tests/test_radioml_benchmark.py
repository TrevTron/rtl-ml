from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "experiments" / "qex_v3" / "radioml2018_benchmark.py"
SPEC = spec_from_file_location("radioml2018_benchmark", MODULE_PATH)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_vectorized_features_match_public_scalar_extractor():
    from src.signal_features import SignalFeatureExtractor

    rng = np.random.default_rng(2026)
    iq = (rng.normal(size=(4, 1024)) + 1j * rng.normal(size=(4, 1024))).astype(np.complex64)
    expected = np.vstack([SignalFeatureExtractor().extract_features(row) for row in iq])
    actual = MODULE.original_features_batch(iq)
    assert actual.shape == (4, 17)
    assert np.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_deterministic_radioml_split_is_disjoint_and_balanced():
    snrs = list(range(-20, 32, 2))
    train, test, train_snrs, test_snrs = MODULE.expected_indices(24, snrs, 3, 2)
    assert train.size == 24 * 26 * 3
    assert test.size == 24 * 26 * 2
    assert len(set(train).intersection(test)) == 0
    assert set(train_snrs) == set(snrs)
    assert set(test_snrs) == set(snrs)

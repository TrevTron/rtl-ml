from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).parents[1] / "experiments" / "qex_v3" / "capture_multiband_background.py"
SPEC = spec_from_file_location("capture_multiband_background", MODULE_PATH)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
import sys
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_dc_correction_removes_constant_offset():
    rng = np.random.default_rng(17)
    samples = rng.normal(size=4096) + 1j * rng.normal(size=4096) + (0.2 - 0.1j)
    corrected = MODULE.dc_correct(samples)
    assert abs(np.mean(corrected)) < 1e-6


def test_interleaved_u8_conversion_has_expected_scale_and_order():
    converted = MODULE.interleaved_u8_to_complex(bytes([0, 255, 128, 127]))
    assert converted.shape == (2,)
    assert np.isclose(converted[0].real, -1.0)
    assert np.isclose(converted[0].imag, 1.0)
    assert converted[1].real > converted[1].imag


def test_spectrum_metrics_are_finite_and_bounded():
    rng = np.random.default_rng(23)
    metrics = MODULE.spectrum_metrics(rng.normal(size=4096) + 1j * rng.normal(size=4096))
    values = np.array(list(vars(metrics).values()))
    assert np.all(np.isfinite(values))
    assert 0 <= metrics.occupied_bin_ratio <= 1
    assert 0 <= metrics.spectral_flatness <= 1


def test_candidates_are_ranked_within_each_band_without_noise_label():
    rows = []
    for band, frequencies in MODULE.BANDS_HZ.items():
        for index, frequency in enumerate(frequencies):
            rows.append(
                {
                    "band": band,
                    "center_frequency_hz": frequency,
                    "metrics": {"occupancy_score": float(len(frequencies) - index)},
                }
            )
    selected = MODULE.select_candidates(rows, per_band=2)
    assert len(selected) == 2 * len(MODULE.BANDS_HZ)
    assert all("semantic_label" not in row for row in selected)
    for band in MODULE.BANDS_HZ:
        assert sum(row["band"] == band for row in selected) == 2

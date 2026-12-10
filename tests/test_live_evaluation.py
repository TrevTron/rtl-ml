import json
import pickle
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.signal_features import SignalFeatureExtractor


def _load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


QEX_V3_DIR = Path(__file__).parents[1] / "experiments" / "qex_v3"
MODULE = _load_module("evaluate_live_capture", QEX_V3_DIR / "evaluate_live_capture.py")
CAPTURE_MODULE = _load_module(
    "capture_multiband_background_for_eval_test",
    QEX_V3_DIR / "capture_multiband_background.py",
)


def _synthetic_u8_iq_bytes(rng: np.random.Generator, count: int, offset: float = 128.4) -> bytes:
    raw = np.clip(np.round(offset + rng.normal(0.0, 24.0, size=count * 2)), 0, 255).astype(np.uint8)
    return raw.tobytes()


def _u8_bytes_to_v2_complex128_dc_removed(raw: bytes) -> np.ndarray:
    values = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
    normalized = (values - 127.5) / 127.5
    samples = normalized[0::2] + 1j * normalized[1::2]
    return samples - np.mean(samples)


def test_normalized_entropy_boundaries():
    assert MODULE.normalized_entropy(np.array([1.0, 0.0, 0.0])) == 0.0
    assert np.isclose(MODULE.normalized_entropy(np.ones(7) / 7), 1.0)


def test_complex64_live_input_does_not_explode_dc_mean_z_scores(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(20260723)
    extractor = SignalFeatureExtractor(sample_rate=1_024_000)
    i_idx = extractor.feature_names.index("i_mean")
    q_idx = extractor.feature_names.index("q_mean")

    # Fit a StandardScaler on complex128 DC-removed captures (matching V2 pyrtlsdr training).
    sample_count = 32_768
    train_features = []
    train_labels = []
    for idx in range(20):
        raw = _synthetic_u8_iq_bytes(rng, sample_count, offset=128.0 + (idx % 3) * 0.3)
        samples_v2 = _u8_bytes_to_v2_complex128_dc_removed(raw)
        train_features.append(extractor.extract_features(samples_v2))
        train_labels.append("class_a" if idx < 10 else "class_b")

    X_train = np.vstack(train_features)
    scaler = StandardScaler().fit(X_train)
    assert scaler.scale_[i_idx] < 1e-15
    assert scaler.scale_[q_idx] < 1e-15

    # Build a live-capture-format complex64 observation from raw uint8 RTL-SDR bytes.
    live_bytes = _synthetic_u8_iq_bytes(rng, sample_count, offset=128.4)
    live_c64 = CAPTURE_MODULE.interleaved_u8_to_complex(live_bytes)
    assert live_c64.dtype == np.complex64

    # Naive complex64 DC removal reproduces the ~1e8-sigma z-score blow-up.
    buggy_dc = live_c64 - np.mean(live_c64)
    buggy_scaled = scaler.transform(extractor.extract_features(buggy_dc).reshape(1, -1))[0]
    assert abs(buggy_scaled[i_idx]) > 1e6 or abs(buggy_scaled[q_idx]) > 1e6

    # Promoting to complex128 before DC removal keeps i_mean and q_mean z-scores bounded.
    for fn in (MODULE.prepare_iq_samples, CAPTURE_MODULE.dc_correct):
        fixed_dc = fn(live_c64)
        assert fixed_dc.dtype == np.complex128
        fixed_scaled = scaler.transform(extractor.extract_features(fixed_dc).reshape(1, -1))[0]
        assert abs(fixed_scaled[i_idx]) < 10.0
        assert abs(fixed_scaled[q_idx]) < 10.0

    # End-to-end check through evaluate_live_capture.main() with a saved complex64 .npz file.
    model = RandomForestClassifier(n_estimators=10, random_state=42).fit(
        scaler.transform(X_train), train_labels
    )
    model_path = tmp_path / "v2_like_model.pkl"
    with model_path.open("wb") as handle:
        pickle.dump({"model": model, "scaler": scaler, "model_name": "Random Forest"}, handle)

    capture_root = tmp_path / "live_captures"
    session_dir = capture_root / "session-2026-07-23T000000-test0001"
    obs_dir = session_dir / "observations"
    obs_dir.mkdir(parents=True)
    obs_rel = "observations/fm_broadcast__88500000hz__gain-auto.npz"
    np.savez_compressed(session_dir / obs_rel, iq=live_c64)
    manifest = {
        "session_id": "test-session-1",
        "session_started_utc": "2026-07-23T00:00:00Z",
        "observations": [
            {
                "path": obs_rel,
                "band": "fm_broadcast",
                "center_frequency_hz": 88_500_000,
                "gain_requested": "auto",
            }
        ],
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    output_path = tmp_path / "live_eval_report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_live_capture.py",
            "--capture-root",
            str(capture_root),
            "--model",
            str(model_path),
            "--output",
            str(output_path),
        ],
    )
    assert MODULE.main() == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(report["observations"]) == 1
    assert report["observations"][0]["max_abs_training_z"] < 10.0

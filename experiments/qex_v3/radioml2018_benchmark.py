#!/usr/bin/env python3
"""Deterministic external benchmark of the public RTL-ML 17-feature method.

The RadioML 2018.01A file remains outside version control and is never
redistributed. The benchmark samples fixed, disjoint offsets from every
modulation/SNR cell so results do not depend on a random train/test split.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.signal_features_v3 import SignalFeatureExtractorV3
from src.signal_features_v4 import SignalFeatureExtractorV4


FEATURE_NAMES = [
    "power_mean", "power_std", "power_max", "power_min",
    "fft_mean", "fft_std", "fft_max", "fft_peak_idx",
    "i_mean", "i_std", "q_mean", "q_std",
    "phase_mean", "phase_std", "phase_diff_mean", "phase_diff_std",
    "bandwidth_ratio",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_classes(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return list(ast.literal_eval(text.split("=", 1)[1].strip()))


def original_features_batch(iq: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of src/signal_features.py for 1024-sample rows."""
    iq = np.asarray(iq, dtype=np.complex64)
    power = np.abs(iq) ** 2
    fft_power = np.abs(np.fft.fft(iq, axis=1)) ** 2
    phase = np.angle(iq)
    phase_diff = np.diff(phase, axis=1)
    threshold = np.max(fft_power, axis=1, keepdims=True) * 0.1
    result = np.column_stack(
        [
            np.mean(power, axis=1), np.std(power, axis=1),
            np.max(power, axis=1), np.min(power, axis=1),
            np.mean(fft_power, axis=1), np.std(fft_power, axis=1),
            np.max(fft_power, axis=1), np.argmax(fft_power, axis=1) / iq.shape[1],
            np.mean(iq.real, axis=1), np.std(iq.real, axis=1),
            np.mean(iq.imag, axis=1), np.std(iq.imag, axis=1),
            np.mean(phase, axis=1), np.std(phase, axis=1),
            np.mean(phase_diff, axis=1), np.std(phase_diff, axis=1),
            np.mean(fft_power > threshold, axis=1),
        ]
    )
    return result.astype(np.float64)


def expected_indices(
    class_count: int, snrs: list[int], train_per_cell: int, test_per_cell: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    snr_count = len(snrs)
    cell_size = 4096
    class_stride = snr_count * cell_size
    train_offsets = np.linspace(0, 3071, train_per_cell, dtype=np.int64)
    test_offsets = np.linspace(3072, 4095, test_per_cell, dtype=np.int64)
    train_indices: list[np.ndarray] = []
    test_indices: list[np.ndarray] = []
    train_snrs: list[np.ndarray] = []
    test_snrs: list[np.ndarray] = []
    for class_id in range(class_count):
        for snr_id, snr in enumerate(snrs):
            base = class_id * class_stride + snr_id * cell_size
            train_indices.append(base + train_offsets)
            test_indices.append(base + test_offsets)
            train_snrs.append(np.full(train_per_cell, snr, dtype=np.int16))
            test_snrs.append(np.full(test_per_cell, snr, dtype=np.int16))
    return (
        np.concatenate(train_indices), np.concatenate(test_indices),
        np.concatenate(train_snrs), np.concatenate(test_snrs),
    )


def extract_rows(dataset, indices: np.ndarray, batch_size: int, feature_set: str) -> np.ndarray:
    rows: list[np.ndarray] = []
    for start in range(0, indices.size, batch_size):
        batch_indices = indices[start : start + batch_size]
        # h5py requires monotonically increasing fancy indices; ours are sorted.
        raw = dataset[batch_indices]
        iq = raw[:, :, 0] + 1j * raw[:, :, 1]
        if feature_set == "public17":
            rows.append(original_features_batch(iq))
        elif feature_set == "v3":
            rows.append(SignalFeatureExtractorV3.extract_features_batch(iq))
        elif feature_set == "combined66":
            rows.append(np.column_stack([original_features_batch(iq), SignalFeatureExtractorV3.extract_features_batch(iq)]))
        else:
            rows.append(
                np.column_stack(
                    [
                        original_features_batch(iq),
                        SignalFeatureExtractorV3.extract_features_batch(iq),
                        SignalFeatureExtractorV4.extract_features_batch(iq),
                    ]
                )
            )
    return np.vstack(rows)


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    confidence = np.max(probabilities, axis=1)
    predicted = np.argmax(probabilities, axis=1)
    correct = predicted == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if np.any(mask):
            value += float(np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(confidence[mask])))
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-cell", type=int, default=96)
    parser.add_argument("--test-per-cell", type=int, default=32)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--feature-set", choices=("public17", "v3", "combined66", "multiscale164"), default="public17")
    args = parser.parse_args()

    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    classes = parse_classes(args.classes)
    with h5py.File(args.hdf5, "r") as handle:
        shape = tuple(handle["X"].shape)
        if shape != (2_555_904, 1024, 2):
            raise ValueError(f"unexpected RadioML X shape: {shape}")
        snrs = sorted(int(value) for value in np.unique(handle["Z"][:, 0]))
        train_idx, test_idx, train_snrs, test_snrs = expected_indices(
            len(classes), snrs, args.train_per_cell, args.test_per_cell
        )
        y_train = np.argmax(handle["Y"][train_idx], axis=1)
        y_test = np.argmax(handle["Y"][test_idx], axis=1)
        x_train = extract_rows(handle["X"], train_idx, args.batch_size, args.feature_set)
        x_test = extract_rows(handle["X"], test_idx, args.batch_size, args.feature_set)

    if set(train_idx).intersection(test_idx):
        raise AssertionError("train/test index overlap")
    model = RandomForestClassifier(
        n_estimators=args.trees,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    probabilities = model.predict_proba(x_test)

    by_snr = {}
    for snr in snrs:
        mask = test_snrs == snr
        by_snr[str(snr)] = {
            "n": int(np.sum(mask)),
            "accuracy": float(accuracy_score(y_test[mask], predicted[mask])),
            "macro_f1": float(f1_score(y_test[mask], predicted[mask], average="macro", zero_division=0)),
        }

    rng = np.random.default_rng(42)
    permuted_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    permuted_model.fit(x_train, rng.permutation(y_train))
    permuted_accuracy = float(accuracy_score(y_test, permuted_model.predict(x_test)))

    if args.feature_set == "public17":
        feature_names = FEATURE_NAMES
    elif args.feature_set == "v3":
        feature_names = SignalFeatureExtractorV3.feature_names
    elif args.feature_set == "combined66":
        feature_names = [f"public17__{name}" for name in FEATURE_NAMES] + [f"v3__{name}" for name in SignalFeatureExtractorV3.feature_names]
    else:
        feature_names = (
            [f"public17__{name}" for name in FEATURE_NAMES]
            + [f"v3__{name}" for name in SignalFeatureExtractorV3.feature_names]
            + [f"v4__{name}" for name in SignalFeatureExtractorV4.feature_names]
        )
    report = {
        "schema_version": "qex-v3-radioml-benchmark-1",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset": {
            "name": "RadioML 2018.01A",
            "source_file": args.hdf5.name,
            "sha256": sha256_file(args.hdf5),
            "shape": list(shape),
            "classes": classes,
            "snrs_db": snrs,
            "license_file_sha256": sha256_file(args.hdf5.parent / "LICENSE.TXT"),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "h5py": h5py.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "method": {
            "feature_set": (
                "public RTL-ML 17 features, vectorized exact equivalent"
                if args.feature_set == "public17"
                else (
                    "QEX V3 49-feature amplitude-normalized candidate"
                    if args.feature_set == "v3"
                    else (
                        "QEX V3 combined public17 plus normalized49 candidate"
                        if args.feature_set == "combined66"
                        else "QEX V4 164-feature global plus short-time candidate"
                    )
                )
            ),
            "feature_names": feature_names,
            "classifier": "RandomForestClassifier",
            "trees": args.trees,
            "random_state": 42,
            "selection": {
                "cell_size": 4096,
                "train_offsets": f"{args.train_per_cell} linearly spaced integers in [0,3071]",
                "test_offsets": f"{args.test_per_cell} linearly spaced integers in [3072,4095]",
                "all_24_classes": True,
                "all_26_snr_levels": True,
            },
            "train_rows": int(train_idx.size),
            "test_rows": int(test_idx.size),
            "index_overlap": 0,
        },
        "results": {
            "accuracy": float(accuracy_score(y_test, predicted)),
            "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y_test, probabilities, labels=np.arange(len(classes)))),
            "ece_10": expected_calibration_error(y_test, probabilities),
            "mean_confidence": float(np.max(probabilities, axis=1).mean()),
            "chance_accuracy": 1.0 / len(classes),
            "permuted_train_label_accuracy": permuted_accuracy,
            "by_snr_db": by_snr,
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=np.arange(len(classes))).tolist(),
            "feature_importances": dict(
                sorted(zip(feature_names, map(float, model.feature_importances_)), key=lambda item: item[1], reverse=True)
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.output_dir / "split_indices.npz",
        train_indices=train_idx,
        test_indices=test_idx,
        train_snrs=train_snrs,
        test_snrs=test_snrs,
    )
    print(json.dumps({"accuracy": report["results"]["accuracy"], "macro_f1": report["results"]["macro_f1"], "permuted_accuracy": permuted_accuracy, "elapsed_seconds": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

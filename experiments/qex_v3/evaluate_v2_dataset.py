#!/usr/bin/env python3
"""Run deterministic QEX V3 audits on the published RTL-ML V2 dataset.

The published training script is left unchanged. This evaluator makes file
ordering and metadata handling explicit, records split membership, and runs the
confounding, ablation, calibration, and perturbation checks requested by the
QEX reviewers.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from signal_features import SignalFeatureExtractor  # noqa: E402


SEED = 42
FEATURE_GROUPS = {
    "power": [0, 1, 2, 3],
    "fft": [4, 5, 6, 7],
    "iq": [8, 9, 10, 11],
    "phase": [12, 13, 14, 15],
    "bandwidth": [16],
}


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def parse_timestamp(value: Any, filename: str) -> float:
    candidates = [str(value or "")]
    match = re.search(r"(20\d{6}_\d{6}(?:_\d{6})?)", filename)
    if match:
        candidates.append(match.group(1))
    formats = (
        "%Y%m%d_%H%M%S_%f",
        "%Y%m%d_%H%M%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
    )
    for candidate in candidates:
        clean = candidate.rstrip("Z")
        for fmt in formats:
            try:
                return datetime.strptime(clean, fmt).replace(tzinfo=timezone.utc).timestamp()
            except ValueError:
                pass
        try:
            return datetime.fromisoformat(clean).timestamp()
        except ValueError:
            pass
    raise ValueError(f"Cannot parse timestamp for {filename!r}: {value!r}")


def assign_sessions(labels: np.ndarray, timestamps: np.ndarray, gap_seconds: int) -> np.ndarray:
    sessions = np.empty(len(labels), dtype=object)
    for label in sorted(set(labels.tolist())):
        indices = np.flatnonzero(labels == label)
        ordered = indices[np.argsort(timestamps[indices], kind="stable")]
        session_number = 0
        previous = None
        for index in ordered:
            current = timestamps[index]
            if previous is not None and current - previous > gap_seconds:
                session_number += 1
            sessions[index] = f"{label}:session-{session_number:03d}"
            previous = current
    return sessions


def extract_or_load_cache(dataset_dir: Path, cache_path: Path, gap_seconds: int) -> dict[str, np.ndarray]:
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        return {key: cached[key] for key in cached.files}

    extractor = SignalFeatureExtractor()
    records: list[dict[str, Any]] = []
    filesystem_rank: dict[str, int] = {}
    for label_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        for rank, filename in enumerate(os.listdir(label_dir)):
            if filename.endswith(".npy"):
                filesystem_rank[f"{label_dir.name}/{filename}"] = rank

        for path in sorted(label_dir.glob("*.npy")):
            data = np.load(path, allow_pickle=True).item()
            samples = np.asarray(data["samples"])
            relative = path.relative_to(dataset_dir).as_posix()
            timestamp_value = data.get("timestamp")
            records.append(
                {
                    "features": extractor.extract_features(samples),
                    "label": str(data.get("label") or label_dir.name),
                    "path": relative,
                    "timestamp": parse_timestamp(timestamp_value, path.name),
                    "timestamp_raw": str(timestamp_value or ""),
                    "center_freq": float(data.get("center_freq", np.nan)),
                    "sample_rate": float(data.get("sample_rate", np.nan)),
                    "snr_db": float(data.get("snr_db", np.nan)),
                    "filesystem_rank": filesystem_rank[relative],
                }
            )

    arrays = {
        "X": np.asarray([record["features"] for record in records], dtype=np.float64),
        "labels": np.asarray([record["label"] for record in records], dtype=object),
        "paths": np.asarray([record["path"] for record in records], dtype=object),
        "timestamps": np.asarray([record["timestamp"] for record in records], dtype=np.float64),
        "timestamps_raw": np.asarray([record["timestamp_raw"] for record in records], dtype=object),
        "center_freqs": np.asarray([record["center_freq"] for record in records], dtype=np.float64),
        "sample_rates": np.asarray([record["sample_rate"] for record in records], dtype=np.float64),
        "snr_db": np.asarray([record["snr_db"] for record in records], dtype=np.float64),
        "filesystem_rank": np.asarray([record["filesystem_rank"] for record in records], dtype=np.int64),
    }
    arrays["sessions"] = assign_sessions(arrays["labels"], arrays["timestamps"], gap_seconds)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)
    return arrays


def per_class_temporal_split(
    labels: np.ndarray, order_values: np.ndarray, train_fraction: float = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    train: list[int] = []
    test: list[int] = []
    for label in sorted(set(labels.tolist())):
        indices = np.flatnonzero(labels == label)
        ordered = indices[np.argsort(order_values[indices], kind="stable")]
        split = int(len(ordered) * train_fraction)
        train.extend(ordered[:split])
        test.extend(ordered[split:])
    return np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correctness = predictions == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            error += selected.mean() * abs(correctness[selected].mean() - confidence[selected].mean())
    return float(error)


def multiclass_brier(y_true: np.ndarray, probabilities: np.ndarray, classes: int) -> float:
    one_hot = np.eye(classes)[y_true]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def fit_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature_indices: Iterable[int] | None = None,
    calibrated: bool = False,
) -> tuple[dict[str, Any], Any, StandardScaler]:
    columns = np.asarray(list(feature_indices) if feature_indices is not None else np.arange(X.shape[1]))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_indices][:, columns])
    X_test = scaler.transform(X[test_indices][:, columns])
    base = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    model: Any = base
    if calibrated:
        model = CalibratedClassifierCV(base, method="sigmoid", cv=5)
    model.fit(X_train, y[train_indices])
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    labels = np.arange(len(np.unique(y)))
    metrics = {
        "accuracy": accuracy_score(y[test_indices], predictions),
        "balanced_accuracy": balanced_accuracy_score(y[test_indices], predictions),
        "macro_f1": f1_score(y[test_indices], predictions, average="macro"),
        "log_loss": log_loss(y[test_indices], probabilities, labels=labels),
        "brier_multiclass": multiclass_brier(y[test_indices], probabilities, len(labels)),
        "expected_calibration_error_10bin": expected_calibration_error(
            y[test_indices], probabilities
        ),
        "mean_confidence": probabilities.max(axis=1).mean(),
        "confusion_matrix": confusion_matrix(y[test_indices], predictions, labels=labels),
        "classification_report": classification_report(
            y[test_indices], predictions, labels=labels, output_dict=True, zero_division=0
        ),
        "feature_indices": columns,
        "test_predictions": predictions,
        "test_probabilities": probabilities,
    }
    return to_builtin(metrics), model, scaler


def dataset_profile(arrays: dict[str, np.ndarray], gap_seconds: int) -> dict[str, Any]:
    labels = arrays["labels"]
    profile: dict[str, Any] = {
        "samples": len(labels),
        "classes": {},
        "session_gap_seconds": gap_seconds,
    }
    for label in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == label)
        frequencies = Counter(arrays["center_freqs"][idx].tolist())
        profile["classes"][label] = {
            "samples": len(idx),
            "frequencies_hz": {str(int(key)): value for key, value in sorted(frequencies.items())},
            "timestamp_min": datetime.fromtimestamp(
                arrays["timestamps"][idx].min(), timezone.utc
            ).isoformat(),
            "timestamp_max": datetime.fromtimestamp(
                arrays["timestamps"][idx].max(), timezone.utc
            ).isoformat(),
            "sessions": sorted(set(arrays["sessions"][idx].tolist())),
        }
    return profile


def frequency_controls(
    X: np.ndarray,
    y: np.ndarray,
    center_freqs: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    labels_text: np.ndarray,
) -> dict[str, Any]:
    frequency_only = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    frequency_only.fit(center_freqs[train_indices, None], y[train_indices])
    frequency_predictions = frequency_only.predict(center_freqs[test_indices, None])

    fm = np.flatnonzero(labels_text == "FM_broadcast")
    fm_frequency_labels = center_freqs[fm].astype(np.int64).astype(str)
    unique, counts = np.unique(fm_frequency_labels, return_counts=True)
    fm_result: dict[str, Any] = {
        "frequencies": dict(zip(unique.tolist(), counts.tolist())),
        "interpretation": "How accurately the 17 features identify which FM station/frequency produced a capture.",
    }
    if len(unique) > 1 and counts.min() >= 5:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        model = make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        )
        scores = cross_val_score(model, X[fm], fm_frequency_labels, cv=cv, scoring="accuracy")
        fm_result.update({"cv_accuracy_mean": scores.mean(), "cv_accuracy_std": scores.std(), "scores": scores})

    return to_builtin(
        {
            "center_frequency_explicit_in_17_features": False,
            "center_frequency_only_service_accuracy": accuracy_score(
                y[test_indices], frequency_predictions
            ),
            "fm_station_frequency_from_17_features": fm_result,
        }
    )


def ablation_suite(
    X: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
) -> dict[str, Any]:
    all_indices = set(range(X.shape[1]))
    variants: dict[str, list[int]] = {"all_17": sorted(all_indices)}
    for name, indices in FEATURE_GROUPS.items():
        variants[f"only_{name}"] = indices
        variants[f"drop_{name}"] = sorted(all_indices - set(indices))
    results = {}
    for name, indices in variants.items():
        metrics, _, _ = fit_evaluate(X, y, train_indices, test_indices, indices)
        results[name] = {
            key: metrics[key]
            for key in ("accuracy", "balanced_accuracy", "macro_f1", "feature_indices")
        }
    return results


def importance_suite(
    X: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    metrics, model, scaler = fit_evaluate(X, y, train_indices, test_indices)
    X_test = scaler.transform(X[test_indices])
    permutation = permutation_importance(
        model,
        X_test,
        y[test_indices],
        n_repeats=20,
        random_state=SEED,
        n_jobs=-1,
    )
    return to_builtin(
        {
            "impurity_importance": dict(zip(feature_names, model.feature_importances_)),
            "permutation_importance_mean": dict(zip(feature_names, permutation.importances_mean)),
            "permutation_importance_std": dict(zip(feature_names, permutation.importances_std)),
            "reference_accuracy": metrics["accuracy"],
        }
    )


def perturbation_suite(
    dataset_dir: Path,
    arrays: dict[str, np.ndarray],
    y: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
) -> dict[str, Any]:
    reference_metrics, model, scaler = fit_evaluate(arrays["X"], y, train_indices, test_indices)
    extractor = SignalFeatureExtractor()
    shifts_hz = [-200_000, -100_000, -50_000, -25_000, 25_000, 50_000, 100_000, 200_000]
    scales = [0.5, 0.75, 1.25, 2.0]
    shifted_features = {shift: [] for shift in shifts_hz}
    scaled_features = {scale: [] for scale in scales}

    for index in test_indices:
        data = np.load(dataset_dir / arrays["paths"][index], allow_pickle=True).item()
        samples = np.asarray(data["samples"])
        sample_rate = float(data.get("sample_rate", 1.024e6))
        n = np.arange(len(samples), dtype=np.float64)
        for shift in shifts_hz:
            translated = samples * np.exp(2j * np.pi * shift * n / sample_rate)
            shifted_features[shift].append(extractor.extract_features(translated))
        for scale in scales:
            scaled_features[scale].append(extractor.extract_features(samples * scale))

    y_test = y[test_indices]
    shift_results = {}
    for shift, features in shifted_features.items():
        probabilities = model.predict_proba(scaler.transform(np.asarray(features)))
        predictions = probabilities.argmax(axis=1)
        shift_results[str(shift)] = {
            "accuracy": accuracy_score(y_test, predictions),
            "mean_confidence": probabilities.max(axis=1).mean(),
        }
    scale_results = {}
    for scale, features in scaled_features.items():
        probabilities = model.predict_proba(scaler.transform(np.asarray(features)))
        predictions = probabilities.argmax(axis=1)
        scale_results[str(scale)] = {
            "accuracy": accuracy_score(y_test, predictions),
            "mean_confidence": probabilities.max(axis=1).mean(),
        }
    return to_builtin(
        {
            "reference_accuracy": reference_metrics["accuracy"],
            "baseband_frequency_translation_hz": shift_results,
            "amplitude_scale": scale_results,
            "qualification": (
                "Baseband translation tests sensitivity to within-capture spectral position; "
                "it is not equivalent to retuning the receiver to another RF band."
            ),
        }
    )


def split_membership(
    arrays: dict[str, np.ndarray], train_indices: np.ndarray, test_indices: np.ndarray
) -> dict[str, Any]:
    def records(indices: np.ndarray) -> list[dict[str, Any]]:
        return [
            {
                "path": arrays["paths"][index],
                "label": arrays["labels"][index],
                "timestamp": arrays["timestamps_raw"][index],
                "center_freq": arrays["center_freqs"][index],
                "session": arrays["sessions"][index],
            }
            for index in indices
        ]

    return to_builtin({"train": records(train_indices), "test": records(test_indices)})


def git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--session-gap-seconds", type=int, default=300)
    parser.add_argument("--run-perturbations", action="store_true")
    args = parser.parse_args()

    started = time.time()
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "feature_cache.npz"
    arrays = extract_or_load_cache(dataset_dir, cache_path, args.session_gap_seconds)
    X = arrays["X"]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(arrays["labels"])

    timestamp_train, timestamp_test = per_class_temporal_split(
        arrays["labels"], arrays["timestamps"]
    )
    filesystem_train, filesystem_test = per_class_temporal_split(
        arrays["labels"], arrays["filesystem_rank"]
    )
    random_train, random_test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
    )

    feature_names = SignalFeatureExtractor().feature_names
    splits = {
        "filesystem_enumeration_legacy": (filesystem_train, filesystem_test),
        "metadata_timestamp_temporal": (timestamp_train, timestamp_test),
        "random_stratified_control": (random_train, random_test),
    }
    split_results = {}
    for name, (train_indices, test_indices) in splits.items():
        metrics, _, _ = fit_evaluate(X, y, train_indices, test_indices)
        split_results[name] = metrics
        (output_dir / f"split_membership_{name}.json").write_text(
            json.dumps(split_membership(arrays, train_indices, test_indices), indent=2) + "\n",
            encoding="utf-8",
        )

    calibrated_metrics, _, _ = fit_evaluate(
        X, y, timestamp_train, timestamp_test, calibrated=True
    )

    rng = np.random.default_rng(SEED)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X[timestamp_train])
    X_test_scaled = scaler.transform(X[timestamp_test])
    negative_model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
    negative_model.fit(X_train_scaled, rng.permutation(y[timestamp_train]))
    negative_accuracy = accuracy_score(y[timestamp_test], negative_model.predict(X_test_scaled))

    profile = dataset_profile(arrays, args.session_gap_seconds)
    session_counts = {
        label: len(details["sessions"]) for label, details in profile["classes"].items()
    }
    group_split_possible = all(count >= 2 for count in session_counts.values())

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head(),
        "dataset_dir": str(dataset_dir),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "seed": SEED,
        },
        "feature_names": feature_names,
        "feature_groups": FEATURE_GROUPS,
        "dataset_profile": profile,
        "split_results": split_results,
        "calibrated_timestamp_split": calibrated_metrics,
        "negative_control_permuted_train_labels_accuracy": negative_accuracy,
        "session_group_holdout": {
            "possible_for_all_classes": group_split_possible,
            "sessions_per_class": session_counts,
            "result": None,
            "reason": None if group_split_possible else (
                "At least one class has fewer than two capture sessions; a leakage-resistant "
                "per-class session holdout cannot be estimated from V2."
            ),
        },
        "frequency_controls": frequency_controls(
            X,
            y,
            arrays["center_freqs"],
            timestamp_train,
            timestamp_test,
            arrays["labels"],
        ),
        "ablations": ablation_suite(X, y, timestamp_train, timestamp_test),
        "feature_importance": importance_suite(
            X, y, timestamp_train, timestamp_test, feature_names
        ),
        "perturbations": None,
        "elapsed_seconds": None,
    }
    if args.run_perturbations:
        report["perturbations"] = perturbation_suite(
            dataset_dir, arrays, y, timestamp_train, timestamp_test
        )
    report["elapsed_seconds"] = time.time() - started

    report = to_builtin(report)
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "classes": label_encoder.classes_.tolist(),
        "filesystem_accuracy": split_results["filesystem_enumeration_legacy"]["accuracy"],
        "timestamp_accuracy": split_results["metadata_timestamp_temporal"]["accuracy"],
        "random_accuracy": split_results["random_stratified_control"]["accuracy"],
        "group_holdout_possible": group_split_possible,
        "frequency_only_accuracy": report["frequency_controls"][
            "center_frequency_only_service_accuracy"
        ],
        "fm_frequency_cv_accuracy": report["frequency_controls"][
            "fm_station_frequency_from_17_features"
        ].get("cv_accuracy_mean"),
        "negative_control_accuracy": negative_accuracy,
        "elapsed_seconds": report["elapsed_seconds"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

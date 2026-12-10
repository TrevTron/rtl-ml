#!/usr/bin/env python3
"""Leakage-resistant classifier selection on the locked RadioML feature split.

Candidate models are ranked on a deterministic validation subset drawn only
from the existing training indices. The locked test indices are evaluated once
for the selected candidate. Feature matrices may be cached locally; the source
dataset and cache are intentionally ignored by git.
"""

from __future__ import annotations

import argparse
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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.qex_v3.radioml2018_benchmark import (
    expected_calibration_error,
    expected_indices,
    extract_rows,
    parse_classes,
    sha256_file,
)


def cache_key(hdf5_path: Path, feature_set: str, train_per_cell: int, test_per_cell: int) -> str:
    payload = f"{sha256_file(hdf5_path)}|{feature_set}|{train_per_cell}|{test_per_cell}|qex-v3-cache-1"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_or_extract(args, classes: list[str], snrs: list[int]):
    train_idx, test_idx, train_snrs, test_snrs = expected_indices(
        len(classes), snrs, args.train_per_cell, args.test_per_cell
    )
    key = cache_key(args.hdf5, args.feature_set, args.train_per_cell, args.test_per_cell)
    if args.cache.exists():
        with np.load(args.cache) as stored:
            if str(stored["cache_key"].item()) == key:
                return (
                    stored["x_train"], stored["x_test"], stored["y_train"], stored["y_test"],
                    train_idx, test_idx, train_snrs, test_snrs, key, True,
                )
    with h5py.File(args.hdf5, "r") as handle:
        x_train = extract_rows(handle["X"], train_idx, args.batch_size, args.feature_set)
        x_test = extract_rows(handle["X"], test_idx, args.batch_size, args.feature_set)
        y_train = np.argmax(handle["Y"][train_idx], axis=1)
        y_test = np.argmax(handle["Y"][test_idx], axis=1)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.cache,
        cache_key=np.asarray(key), x_train=x_train, x_test=x_test,
        y_train=y_train, y_test=y_test,
    )
    return x_train, x_test, y_train, y_test, train_idx, test_idx, train_snrs, test_snrs, key, False


def candidates() -> dict[str, object]:
    return {
        "random_forest_400": RandomForestClassifier(
            n_estimators=400, random_state=42, n_jobs=-1,
            class_weight="balanced_subsample", max_features="sqrt",
        ),
        "extra_trees_500_sqrt": ExtraTreesClassifier(
            n_estimators=500, random_state=42, n_jobs=-1,
            class_weight="balanced", max_features="sqrt",
        ),
        "extra_trees_400_half": ExtraTreesClassifier(
            n_estimators=400, random_state=42, n_jobs=-1,
            class_weight="balanced", max_features=0.5,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=160, max_leaf_nodes=31,
            l2_regularization=0.1, random_state=42,
        ),
        "mlp_256_128": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(256, 128), batch_size=512,
                early_stopping=True, validation_fraction=0.1,
                max_iter=120, random_state=42,
            ),
        ),
    }


def metrics(y_true: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, probabilities, labels=np.arange(probabilities.shape[1]))),
        "ece_10": expected_calibration_error(y_true, probabilities),
        "mean_confidence": float(np.max(probabilities, axis=1).mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-set", choices=("public17", "v3", "combined66", "multiscale164"), default="combined66")
    parser.add_argument("--train-per-cell", type=int, default=96)
    parser.add_argument("--test-per-cell", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    started = time.perf_counter()
    classes = parse_classes(args.classes)
    with h5py.File(args.hdf5, "r") as handle:
        shape = tuple(handle["X"].shape)
        snrs = sorted(int(value) for value in np.unique(handle["Z"][:, 0]))
    if shape != (2_555_904, 1024, 2):
        raise ValueError(f"unexpected RadioML X shape: {shape}")

    (x_train, x_test, y_train, y_test, train_idx, test_idx,
     train_snrs, test_snrs, key, cache_hit) = load_or_extract(args, classes, snrs)
    if np.intersect1d(train_idx, test_idx).size:
        raise AssertionError("train/test index overlap")

    # Every 6th row inside each ordered class/SNR cell is validation-only.
    row_in_cell = np.arange(y_train.size) % args.train_per_cell
    validation_mask = row_in_cell % 6 == 5
    fit_mask = ~validation_mask
    selection_results = []
    for name, model in candidates().items():
        candidate_started = time.perf_counter()
        model.fit(x_train[fit_mask], y_train[fit_mask])
        predicted = model.predict(x_train[validation_mask])
        probabilities = model.predict_proba(x_train[validation_mask])
        selection_results.append({
            "name": name,
            **metrics(y_train[validation_mask], predicted, probabilities),
            "elapsed_seconds": time.perf_counter() - candidate_started,
        })
        print(json.dumps(selection_results[-1]), flush=True)

    selected = max(selection_results, key=lambda row: (row["macro_f1"], row["accuracy"]))["name"]
    final_model = candidates()[selected]
    final_model.fit(x_train, y_train)
    predicted = final_model.predict(x_test)
    probabilities = final_model.predict_proba(x_test)
    final_metrics = metrics(y_test, predicted, probabilities)

    by_snr = {}
    for snr in snrs:
        mask = test_snrs == snr
        by_snr[str(snr)] = {
            "n": int(mask.sum()),
            "accuracy": float(accuracy_score(y_test[mask], predicted[mask])),
            "macro_f1": float(f1_score(y_test[mask], predicted[mask], average="macro", zero_division=0)),
        }
    final_metrics["accuracy_snr_ge_0"] = float(accuracy_score(y_test[test_snrs >= 0], predicted[test_snrs >= 0]))
    final_metrics["accuracy_snr_ge_10"] = float(accuracy_score(y_test[test_snrs >= 10], predicted[test_snrs >= 10]))
    final_metrics["by_snr_db"] = by_snr
    final_metrics["confusion_matrix"] = confusion_matrix(y_test, predicted, labels=np.arange(len(classes))).tolist()

    rng = np.random.default_rng(42)
    control = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_features="sqrt")
    control.fit(x_train, rng.permutation(y_train))
    final_metrics["permuted_train_label_accuracy"] = float(accuracy_score(y_test, control.predict(x_test)))

    report = {
        "schema_version": "qex-v3-radioml-model-selection-1",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset": {
            "name": "RadioML 2018.01A", "shape": list(shape), "classes": classes,
            "snrs_db": snrs, "hdf5_sha256": sha256_file(args.hdf5),
        },
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "h5py": h5py.__version__, "scikit_learn": sklearn.__version__,
        },
        "protocol": {
            "feature_set": args.feature_set, "cache_key": key, "cache_hit": cache_hit,
            "train_rows": int(y_train.size), "selection_fit_rows": int(fit_mask.sum()),
            "validation_rows": int(validation_mask.sum()), "test_rows": int(y_test.size),
            "train_test_index_overlap": 0,
            "selection_rule": "maximum validation macro-F1; accuracy tie-break",
            "test_boundary": "locked test evaluated only for selected candidate in this script",
        },
        "selection_results": selection_results,
        "selected_model": selected,
        "test_results": final_metrics,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "model_selection_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, **{k: v for k, v in final_metrics.items() if not isinstance(v, (dict, list))}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

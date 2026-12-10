#!/usr/bin/env python3
"""Training-only LightGBM selection followed by one locked RadioML test."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

from radioml2018_benchmark import expected_calibration_error, parse_classes


def metric_block(y_true, predicted, probabilities):
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, probabilities, labels=np.arange(probabilities.shape[1]))),
        "ece_10": expected_calibration_error(y_true, probabilities),
        "mean_confidence": float(np.max(probabilities, axis=1).mean()),
    }


def parameter_candidates():
    common = {
        "objective": "multiclass", "n_estimators": 1200, "learning_rate": 0.04,
        "subsample": 0.9, "subsample_freq": 1, "colsample_bytree": 0.85,
        "reg_lambda": 0.2, "random_state": 42, "n_jobs": -1, "verbosity": -1,
        "deterministic": True, "force_col_wise": True,
    }
    return {
        "lgbm_leaves31": {**common, "num_leaves": 31, "min_child_samples": 20},
        "lgbm_leaves63": {**common, "num_leaves": 63, "min_child_samples": 25},
        "lgbm_leaves127": {**common, "num_leaves": 127, "min_child_samples": 35},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-set", default="combined66")
    parser.add_argument("--train-per-cell", type=int, default=96)
    args = parser.parse_args()
    started = time.perf_counter()

    with np.load(args.cache) as stored:
        x_train, x_test = stored["x_train"], stored["x_test"]
        y_train, y_test = stored["y_train"], stored["y_test"]
        feature_cache_key = str(stored["cache_key"].item())
    with np.load(args.split) as split:
        train_indices, test_indices = split["train_indices"], split["test_indices"]
        test_snrs = split["test_snrs"]
    if np.intersect1d(train_indices, test_indices).size:
        raise AssertionError("train/test index overlap")
    classes = parse_classes(args.classes)

    row_in_cell = np.arange(y_train.size) % args.train_per_cell
    validation_mask = row_in_cell % 6 == 5
    fit_mask = ~validation_mask
    selection_results = []
    for name, params in parameter_candidates().items():
        candidate_started = time.perf_counter()
        model = lgb.LGBMClassifier(**params)
        model.fit(
            x_train[fit_mask], y_train[fit_mask],
            eval_set=[(x_train[validation_mask], y_train[validation_mask])],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        predicted = model.predict(x_train[validation_mask])
        probabilities = model.predict_proba(x_train[validation_mask])
        selection_results.append({
            "name": name, "best_iteration": int(model.best_iteration_),
            **metric_block(y_train[validation_mask], predicted, probabilities),
            "elapsed_seconds": time.perf_counter() - candidate_started,
        })
        print(json.dumps(selection_results[-1]), flush=True)

    selected_row = max(selection_results, key=lambda row: (row["macro_f1"], row["accuracy"]))
    selected_params = parameter_candidates()[selected_row["name"]]
    selected_params["n_estimators"] = selected_row["best_iteration"]
    model = lgb.LGBMClassifier(**selected_params)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    probabilities = model.predict_proba(x_test)
    results = metric_block(y_test, predicted, probabilities)
    results["accuracy_snr_ge_0"] = float(accuracy_score(y_test[test_snrs >= 0], predicted[test_snrs >= 0]))
    results["accuracy_snr_ge_10"] = float(accuracy_score(y_test[test_snrs >= 10], predicted[test_snrs >= 10]))
    results["by_snr_db"] = {
        str(snr): {
            "n": int(np.sum(test_snrs == snr)),
            "accuracy": float(accuracy_score(y_test[test_snrs == snr], predicted[test_snrs == snr])),
            "macro_f1": float(f1_score(y_test[test_snrs == snr], predicted[test_snrs == snr], average="macro", zero_division=0)),
        }
        for snr in sorted(np.unique(test_snrs))
    }
    results["confusion_matrix"] = confusion_matrix(y_test, predicted, labels=np.arange(len(classes))).tolist()

    rng = np.random.default_rng(42)
    control = lgb.LGBMClassifier(**selected_params)
    control.fit(x_train, rng.permutation(y_train))
    results["permuted_train_label_accuracy"] = float(accuracy_score(y_test, control.predict(x_test)))

    report = {
        "schema_version": "qex-v3-radioml-lightgbm-1",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scikit_learn": sklearn.__version__, "lightgbm": lgb.__version__,
        },
        "protocol": {
            "feature_set": args.feature_set, "feature_cache_key": feature_cache_key,
            "train_rows": int(y_train.size), "selection_fit_rows": int(fit_mask.sum()),
            "validation_rows": int(validation_mask.sum()), "test_rows": int(y_test.size),
            "train_test_index_overlap": 0,
            "selection_rule": "maximum validation macro-F1; accuracy tie-break",
            "test_boundary": "locked test evaluated only for selected candidate in this script",
        },
        "selection_results": selection_results,
        "selected_model": selected_row["name"],
        "selected_n_estimators": selected_row["best_iteration"],
        "test_results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": report["selected_model"], "iterations": report["selected_n_estimators"], **{k: v for k, v in results.items() if not isinstance(v, (dict, list))}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

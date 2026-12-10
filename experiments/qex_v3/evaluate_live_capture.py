#!/usr/bin/env python3
"""Evaluate closed-set RTL-ML behavior on unlabeled live observations.

No accuracy is reported because the multi-band survey captures do not have
semantic ground truth. The useful evidence is prediction confidence, feature
domain shift, and cross-session repeatability at matching tuner settings.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.signal_features import SignalFeatureExtractor


def normalized_entropy(probabilities: np.ndarray) -> float:
    values = np.asarray(probabilities, dtype=float)
    values = values[values > 0]
    if values.size <= 1:
        return 0.0
    return float(-np.sum(values * np.log(values)) / np.log(probabilities.size))


def load_bundle(path: Path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with path.open("rb") as handle:
            bundle = pickle.load(handle)
    return bundle, [str(item.message) for item in caught]


def prepare_iq_samples(samples: np.ndarray) -> np.ndarray:
    """Promote IQ samples to complex128 before DC removal.

    V2's published StandardScaler was fitted on complex128 captures after
    complex128 DC mean removal, leaving i_mean and q_mean standard deviations
    near 7e-18. Subtracting the mean in complex64 leaves float32 roundoff
    residuals near 1e-9, which inflates i_mean and q_mean z-scores to 1e8-1e9.
    """
    values = np.asarray(samples, dtype=np.complex128)
    return values - np.mean(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bundle, model_load_warnings = load_bundle(args.model)
    model = bundle["model"]
    scaler = bundle["scaler"]
    extractor = SignalFeatureExtractor(sample_rate=1_024_000)
    rows: list[dict] = []
    session_summaries: list[dict] = []

    for manifest_path in sorted(args.capture_root.glob("session-*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        session_rows = []
        for observation in manifest["observations"]:
            sample_path = manifest_path.parent / observation["path"]
            with np.load(sample_path) as stored:
                samples = prepare_iq_samples(stored["iq"])
            features = extractor.extract_features(samples).reshape(1, -1)
            scaled = scaler.transform(features)
            prediction = str(model.predict(scaled)[0])
            probabilities = model.predict_proba(scaled)[0]
            classes = [str(value) for value in model.classes_]
            probability_map = dict(zip(classes, map(float, probabilities)))
            row = {
                "session_id": manifest["session_id"],
                "session_started_utc": manifest["session_started_utc"],
                "path": observation["path"],
                "band": observation["band"],
                "center_frequency_hz": observation["center_frequency_hz"],
                "gain_requested": observation["gain_requested"],
                "semantic_ground_truth": None,
                "prediction": prediction,
                "max_vote_fraction": float(np.max(probabilities)),
                "normalized_entropy": normalized_entropy(probabilities),
                "probabilities": probability_map,
                "max_abs_training_z": float(np.max(np.abs(scaled))),
                "features_outside_3_sigma": int(np.sum(np.abs(scaled) > 3)),
                "warning": "Closed-set prediction on unlabeled spectrum; not an accuracy measurement.",
            }
            rows.append(row)
            session_rows.append(row)
        session_summaries.append(
            {
                "session_id": manifest["session_id"],
                "started_utc": manifest["session_started_utc"],
                "observations": len(session_rows),
                "prediction_counts": dict(Counter(row["prediction"] for row in session_rows)),
                "mean_max_vote_fraction": float(np.mean([row["max_vote_fraction"] for row in session_rows])),
                "max_vote_fraction_ge_0_9": int(sum(row["max_vote_fraction"] >= 0.9 for row in session_rows)),
                "outside_training_3_sigma": int(sum(row["features_outside_3_sigma"] > 0 for row in session_rows)),
            }
        )

    matching = defaultdict(list)
    for row in rows:
        key = (row["band"], row["center_frequency_hz"], str(row["gain_requested"]))
        matching[key].append(row)
    repeated = [values for values in matching.values() if len({row["session_id"] for row in values}) > 1]
    agreements = [len({row["prediction"] for row in group}) == 1 for group in repeated]
    report = {
        "schema_version": "qex-v3-live-evaluation-1",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model": str(args.model),
        "model_load_warnings": model_load_warnings,
        "model_classes": [str(value) for value in model.classes_],
        "interpretation_boundary": "These captures are unlabeled. Report prediction behavior and repeatability only; do not report accuracy or call selected candidates noise.",
        "sessions": session_summaries,
        "cross_session": {
            "matching_band_frequency_gain_groups": len(repeated),
            "prediction_agreement_groups": int(sum(agreements)),
            "prediction_agreement_rate": float(np.mean(agreements)) if agreements else None,
        },
        "observations": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sessions": len(session_summaries), "observations": len(rows), **report["cross_session"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

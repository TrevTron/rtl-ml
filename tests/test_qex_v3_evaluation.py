import importlib.util
from pathlib import Path

import numpy as np


def load_evaluator():
    path = Path(__file__).parents[1] / "experiments" / "qex_v3" / "evaluate_v2_dataset.py"
    spec = importlib.util.spec_from_file_location("qex_v3_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_timestamp_parser_accepts_capture_filename():
    evaluator = load_evaluator()
    parsed = evaluator.parse_timestamp(None, "APRS_20260326_010905_578153.npy")
    assert parsed > 0


def test_temporal_split_is_per_class_and_ordered():
    evaluator = load_evaluator()
    labels = np.array(["a", "a", "a", "a", "a", "b", "b", "b", "b", "b"])
    timestamps = np.array([5, 1, 4, 2, 3, 50, 10, 40, 20, 30], dtype=float)
    train, test = evaluator.per_class_temporal_split(labels, timestamps)
    assert set(train.tolist()) == {1, 2, 3, 4, 6, 7, 8, 9}
    assert set(test.tolist()) == {0, 5}


def test_session_assignment_splits_on_gap():
    evaluator = load_evaluator()
    labels = np.array(["a", "a", "a", "b", "b"], dtype=object)
    timestamps = np.array([0, 10, 1000, 0, 20], dtype=float)
    sessions = evaluator.assign_sessions(labels, timestamps, gap_seconds=300)
    assert sessions.tolist() == ["a:session-000", "a:session-000", "a:session-001", "b:session-000", "b:session-000"]


def test_expected_calibration_error_is_zero_for_correct_certainty():
    evaluator = load_evaluator()
    y = np.array([0, 1])
    probabilities = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert evaluator.expected_calibration_error(y, probabilities) == 0.0

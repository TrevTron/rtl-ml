#!/usr/bin/env python3
"""Compact raw-IQ CNN on the locked RadioML 2018.01A split.

The architecture and optimizer are fixed before the locked test is read.
Early stopping uses a deterministic subset of the training partition only.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.qex_v3.radioml2018_benchmark import (
    expected_calibration_error,
    expected_indices,
    parse_classes,
)


class CompactIQCNN(nn.Module):
    """CPU-optimized standard CNN retaining an eight-bin time grid."""

    def __init__(self, class_count: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 192, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(192), nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(192 * 8, 256),
            nn.GELU(), nn.Dropout(0.25), nn.Linear(256, class_count),
        )

    def forward(self, values):
        # Per-observation DC removal and RMS normalization. This prevents the
        # network from exploiting absolute generator amplitude.
        values = values - values.mean(dim=2, keepdim=True)
        rms = torch.sqrt(torch.mean(values.square(), dim=(1, 2), keepdim=True) + 1e-12)
        values = values / rms
        return self.classifier(self.features(values))


def set_determinism(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.set_num_interop_threads(1)


def load_rows(hdf5_path: Path, indices: np.ndarray, cache_path: Path, batch_size: int = 256) -> np.ndarray:
    expected_shape = (indices.size, 2, 1024)
    if cache_path.exists():
        cached = np.load(cache_path, mmap_mode="r")
        if cached.shape != expected_shape or cached.dtype != np.float32:
            raise ValueError(f"unexpected raw cache layout: {cache_path} {cached.shape} {cached.dtype}")
        return cached
    rows = []
    with h5py.File(hdf5_path, "r") as handle:
        dataset = handle["X"]
        for start in range(0, indices.size, batch_size):
            batch_indices = indices[start : start + batch_size]
            rows.append(np.asarray(dataset[batch_indices], dtype=np.float32).transpose(0, 2, 1))
    result = np.concatenate(rows, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, result, allow_pickle=False)
    return result


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    probabilities = []
    labels = []
    for values, target in loader:
        logits = model(values.to(device))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(target.numpy())
    return np.concatenate(labels), np.vstack(probabilities)


def train_model(x, y, fit_mask, validation_mask, class_count, max_epochs, patience, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model = CompactIQCNN(class_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.02)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x[fit_mask]), torch.from_numpy(y[fit_mask]).long()),
        batch_size=256, shuffle=True, num_workers=0, generator=generator,
    )
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(x[validation_mask]), torch.from_numpy(y[validation_mask]).long()),
        batch_size=512, shuffle=False, num_workers=0,
    )
    best_state = None
    best_f1 = -1.0
    stale = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_rows = 0
        for values, target in train_loader:
            values, target = values.to(device), target.to(device)
            # A single random carrier-phase rotation per batch is label-safe.
            angle = torch.rand((), generator=generator) * (2 * np.pi)
            cosine, sine = torch.cos(angle), torch.sin(angle)
            i, q = values[:, 0].clone(), values[:, 1].clone()
            values[:, 0] = i * cosine - q * sine
            values[:, 1] = i * sine + q * cosine
            optimizer.zero_grad(set_to_none=True)
            logits = model(values)
            loss = loss_fn(logits, target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * target.size(0)
            total_rows += target.size(0)
        val_y, val_probability = infer(model, validation_loader, device)
        val_prediction = np.argmax(val_probability, axis=1)
        val_f1 = float(f1_score(val_y, val_prediction, average="macro", zero_division=0))
        val_accuracy = float(accuracy_score(val_y, val_prediction))
        scheduler.step(val_f1)
        row = {
            "epoch": epoch, "train_loss": total_loss / total_rows,
            "validation_accuracy": val_accuracy, "validation_macro_f1": val_f1,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "elapsed_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if val_f1 > best_f1 + 1e-5:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    return model, history


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--raw-cache-dir", type=Path, required=True)
    parser.add_argument("--train-per-cell", type=int, default=96)
    parser.add_argument("--test-per-cell", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=18)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    set_determinism()
    started = time.perf_counter()
    classes = parse_classes(args.classes)
    with h5py.File(args.hdf5, "r") as handle:
        shape = tuple(handle["X"].shape)
        snrs = sorted(int(value) for value in np.unique(handle["Z"][:, 0]))
        train_idx, test_idx, train_snrs, test_snrs = expected_indices(
            len(classes), snrs, args.train_per_cell, args.test_per_cell
        )
        y_train = np.argmax(handle["Y"][train_idx], axis=1).astype(np.int64)
        y_test = np.argmax(handle["Y"][test_idx], axis=1).astype(np.int64)
    if np.intersect1d(train_idx, test_idx).size:
        raise AssertionError("train/test index overlap")

    cache_prefix = f"{args.dataset_sha256[:16]}-train{args.train_per_cell}-test{args.test_per_cell}"
    x_train = load_rows(args.hdf5, train_idx, args.raw_cache_dir / f"{cache_prefix}-train.npy")
    row_in_cell = np.arange(y_train.size) % args.train_per_cell
    validation_mask = row_in_cell % 6 == 5
    fit_mask = ~validation_mask
    model, history = train_model(
        x_train, y_train, fit_mask, validation_mask, len(classes), args.max_epochs, args.patience
    )

    # The locked test data is loaded only after architecture selection/training.
    x_test = load_rows(args.hdf5, test_idx, args.raw_cache_dir / f"{cache_prefix}-test.npy")
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test).long()),
        batch_size=512, shuffle=False, num_workers=0,
    )
    test_y, probability = infer(model, test_loader, torch.device("cpu"))
    predicted = np.argmax(probability, axis=1)
    results = {
        "accuracy": float(accuracy_score(test_y, predicted)),
        "macro_f1": float(f1_score(test_y, predicted, average="macro", zero_division=0)),
        "log_loss": float(log_loss(test_y, probability, labels=np.arange(len(classes)))),
        "ece_10": expected_calibration_error(test_y, probability),
        "mean_confidence": float(np.max(probability, axis=1).mean()),
        "accuracy_snr_ge_0": float(accuracy_score(test_y[test_snrs >= 0], predicted[test_snrs >= 0])),
        "accuracy_snr_ge_10": float(accuracy_score(test_y[test_snrs >= 10], predicted[test_snrs >= 10])),
        "by_snr_db": {
            str(snr): {
                "n": int(np.sum(test_snrs == snr)),
                "accuracy": float(accuracy_score(test_y[test_snrs == snr], predicted[test_snrs == snr])),
                "macro_f1": float(f1_score(test_y[test_snrs == snr], predicted[test_snrs == snr], average="macro", zero_division=0)),
            }
            for snr in snrs
        },
        "confusion_matrix": confusion_matrix(test_y, predicted, labels=np.arange(len(classes))).tolist(),
    }

    # Full-pipeline negative control: same architecture, permuted training labels,
    # bounded to six epochs because validation should remain at chance.
    rng = np.random.default_rng(42)
    permuted_y = rng.permutation(y_train)
    control, control_history = train_model(
        x_train, permuted_y, fit_mask, validation_mask, len(classes), 6, 3, seed=43
    )
    _, control_probability = infer(control, test_loader, torch.device("cpu"))
    results["permuted_train_label_accuracy"] = float(
        accuracy_score(test_y, np.argmax(control_probability, axis=1))
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "compact_iq_cnn_state.pt"
    torch.save({"state_dict": model.state_dict(), "classes": classes, "architecture": "CompactIQCNN"}, checkpoint_path)
    report = {
        "schema_version": "qex-v3-radioml-cnn-1",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset": {"name": "RadioML 2018.01A", "shape": list(shape), "sha256": args.dataset_sha256, "classes": classes, "snrs_db": snrs},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scikit_learn": sklearn.__version__, "torch": torch.__version__, "device": "cpu", "threads": torch.get_num_threads()},
        "protocol": {
            "train_rows": int(y_train.size), "selection_fit_rows": int(fit_mask.sum()),
            "validation_rows": int(validation_mask.sum()), "test_rows": int(y_test.size),
            "train_test_index_overlap": 0, "random_state": 42,
            "normalization": "per-observation I/Q DC removal and joint RMS normalization",
            "augmentation": "training-only batch carrier-phase rotation",
            "test_boundary": "test X loaded only after fixed architecture early stopping on training-only validation",
        },
        "model": {"name": "CompactIQCNN-standard-v3", "parameters": int(sum(p.numel() for p in model.parameters())), "checkpoint": checkpoint_path.name},
        "training_history": history,
        "control_training_history": control_history,
        "test_results": results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if not isinstance(v, (dict, list))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

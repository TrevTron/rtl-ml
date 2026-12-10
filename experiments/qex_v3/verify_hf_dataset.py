#!/usr/bin/env python3
"""Verify a local RTL-ML dataset against Hugging Face LFS SHA-256 metadata.

This tool is deliberately read-only with respect to the dataset. It records the
exact dataset revision, expected and observed file inventories, and every
mismatch in a JSON report suitable for a reproducibility bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def lfs_sha256(entry: Any) -> str | None:
    lfs = getattr(entry, "lfs", None)
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get("sha256") or lfs.get("oid")
    return getattr(lfs, "sha256", None) or getattr(lfs, "oid", None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--repo-id", default="TrevTron/rtl-ml-dataset")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prefix", default="datasets_validated/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    api = HfApi()
    info = api.dataset_info(args.repo_id, revision=args.revision)
    entries = api.list_repo_tree(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        recursive=True,
        expand=True,
    )

    expected: dict[str, dict[str, Any]] = {}
    for entry in entries:
        repo_path = getattr(entry, "path", "")
        if not repo_path.startswith(args.prefix) or not repo_path.endswith(".npy"):
            continue
        relative = repo_path[len(args.prefix) :]
        expected[relative] = {
            "size": int(getattr(entry, "size", 0)),
            "sha256": lfs_sha256(entry),
        }

    local_paths = {
        path.relative_to(dataset_dir).as_posix(): path
        for path in dataset_dir.rglob("*.npy")
    }

    missing = sorted(set(expected) - set(local_paths))
    unexpected = sorted(set(local_paths) - set(expected))
    mismatches: list[dict[str, Any]] = []
    verified_files: list[dict[str, Any]] = []

    for relative in sorted(set(expected) & set(local_paths)):
        path = local_paths[relative]
        observed_size = path.stat().st_size
        observed_sha256 = sha256_file(path)
        record = {
            "path": relative,
            "size": observed_size,
            "sha256": observed_sha256,
        }
        verified_files.append(record)
        problems = []
        if observed_size != expected[relative]["size"]:
            problems.append("size")
        expected_sha = expected[relative]["sha256"]
        if expected_sha is None or observed_sha256 != expected_sha:
            problems.append("sha256")
        if problems:
            mismatches.append(
                {
                    "path": relative,
                    "problems": problems,
                    "expected": expected[relative],
                    "observed": record,
                }
            )

    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repository": args.repo_id,
        "requested_revision": args.revision,
        "resolved_revision": info.sha,
        "dataset_dir": str(dataset_dir),
        "expected_file_count": len(expected),
        "observed_file_count": len(local_paths),
        "expected_bytes": sum(item["size"] for item in expected.values()),
        "observed_bytes": sum(path.stat().st_size for path in local_paths.values()),
        "missing": missing,
        "unexpected": unexpected,
        "mismatches": mismatches,
        "verified": not missing and not unexpected and not mismatches,
        "files": verified_files,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({key: report[key] for key in (
        "resolved_revision",
        "expected_file_count",
        "observed_file_count",
        "expected_bytes",
        "observed_bytes",
        "verified",
    )}, indent=2))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

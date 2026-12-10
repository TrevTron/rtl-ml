#!/usr/bin/env python3
"""Reject a public RTL-ML release that contains manuscript or contact data."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


FORBIDDEN_PATHS = (
    re.compile(r"(^|/)private_submission/", re.I),
    re.compile(r"(^|/)output/pdf/", re.I),
    re.compile(r"docs/qex_v3/.*(?:manuscript|revised_final).*\.(?:docx|pdf|txt)$", re.I),
)
PRIVATE_PATTERNS = (
    ("email address", re.compile(rb"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
    (
        "street address",
        re.compile(
            rb"\b\d{1,6}\s+[A-Z0-9 .'-]{3,60}\s"
            rb"(?:RD|ROAD|ST|STREET|AVE|AVENUE|BLVD|LANE|LN|DRIVE|DR)\b",
            re.I,
        ),
    ),
)


def tracked_paths() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    return [Path(value.decode("utf-8")) for value in result.stdout.split(b"\0") if value]


def main() -> int:
    failures: list[str] = []
    for path in tracked_paths():
        normalized = path.as_posix()
        if any(pattern.search(normalized) for pattern in FORBIDDEN_PATHS):
            failures.append(f"forbidden tracked path: {normalized}")
            continue
        if path.suffix.lower() not in {".md", ".txt", ".py", ".json", ".yaml", ".yml", ".csv"}:
            continue
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            continue
        data = re.sub(rb"\bqex@arrl\.org\b", b"[official QEX contact]", data, flags=re.I)
        for label, pattern in PRIVATE_PATTERNS:
            if pattern.search(data):
                failures.append(f"{label} in tracked text: {normalized}")

    if failures:
        print("public release gate failed")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("public release gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

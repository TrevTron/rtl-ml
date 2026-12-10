#!/usr/bin/env python3
"""Fail when publication-facing drafts regress to disproven RTL-ML claims."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


DEFAULT_TARGETS = (
    Path("README.md"),
    Path("docs/qex_v3/HUGGINGFACE_DATASET_CARD_V3.md"),
    Path("docs/qex_v3/BLOG_CORRECTIONS_V3.md"),
    Path("docs/qex_v3/RADIOML2018_RESULTS.md"),
    Path("docs/qex_v3/LIVE_CAPTURE_RESULTS.md"),
    Path("docs/qex_v3/PUBLISHING_GATE.md"),
)


UNSAFE_PATTERNS = {
    "v2_as_modulation_accuracy": re.compile(r"96\.(?:9|875)%[^.\n]{0,100}modulation (?:classification|recognition) accuracy", re.I),
    "proven_unseen_frequency": re.compile(r"(?<!not )(?<!never )(?:proves?|demonstrates?|shows?)[^.\n]{0,100}(?:unseen[- ]frequency|frequency[- ]invariant) generalization", re.I),
    "universal_noise_affirmation": re.compile(r"(?:is|defines?|represents?) (?:a |the )?universal (?:rf )?noise", re.I),
    "vote_as_probability": re.compile(r"(?:tree[- ]vote|vote fraction)[^.\n]{0,80}(?:is|as) (?:a )?(?:calibrated )?(?:confidence|probability)(?![^.\n]{0,30}(?:not|isn't))", re.I),
    "conditional_as_overall": re.compile(r"(?:overall|all[- ]snr)(?: accuracy)?\s*(?:is|was|=|of|:)\s*76\.634%|76\.634%\s+(?:overall|all[- ]snr)(?: accuracy)?", re.I),
    "v1_absolute_no_signal": re.compile(r"not a single one contained a real signal|every (?:v1 )?sample was (?:essentially )?noise", re.I),
    "blanket_v4_driver_claim": re.compile(r"(?:the )?(?:stock|default) driver does not support (?:the )?(?:r828d|v4)", re.I),
    "v4_fixed_price": re.compile(r"rtl-sdr(?: blog)? v4[^.\n]{0,40}\$40\b", re.I),
    "marginal_bound_as_domain_detector": re.compile(r"(?:3[- ]sigma|three[- ]sigma)[^.\n]{0,100}(?:outside|out of) (?:the )?(?:v2 )?training (?:feature )?domain", re.I),
    "exploratory_as_untouched": re.compile(r"48\.953%\s+(?:is|was|provides?)\s+(?:an?\s+)?(?:untouched|pre[- ]registered|unbiased) (?:final[- ]model )?(?:estimate|test)", re.I),
}


def audit_text(text: str) -> list[str]:
    return [name for name, pattern in UNSAFE_PATTERNS.items() if pattern.search(text)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, default=list(DEFAULT_TARGETS))
    args = parser.parse_args()
    failures = []
    for path in args.paths:
        if not path.exists():
            failures.append(f"missing:{path}")
            continue
        for name in audit_text(path.read_text(encoding="utf-8")):
            failures.append(f"{path}:{name}")
    if failures:
        print("claim gate failed")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print(f"claim gate passed ({len(args.paths)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

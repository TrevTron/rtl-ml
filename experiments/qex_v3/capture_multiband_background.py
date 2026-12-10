#!/usr/bin/env python3
"""Capture auditable, unlabeled RTL-SDR observations across multiple bands.

This is intentionally separate from the seven-class training dataset.  A low
occupancy score is only a survey result; it is not ground truth for a "noise"
class.  Each saved observation carries enough metadata to group by capture
session, frequency, gain, and hardware in later evaluations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import socket
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np


SAMPLE_RATE = 1_024_000
DEFAULT_SURVEY_SECONDS = 0.16
DEFAULT_CAPTURE_SECONDS = 0.50
DEFAULT_GAINS = ("auto", "20", "40")

# Candidate points are deliberately spread across services and bands. They are
# not presumed empty. The survey ranks them only within their own band.
BANDS_HZ: dict[str, tuple[float, ...]] = {
    "fm_broadcast": (88.5e6, 93.3e6, 98.7e6, 101.1e6, 105.7e6),
    "airband": (118.5e6, 121.5e6, 125.0e6, 128.0e6, 132.0e6, 136.0e6),
    "vhf_amateur": (144.39e6, 145.50e6, 146.52e6, 147.42e6),
    "vhf_high": (151.82e6, 154.60e6, 162.40e6, 166.0e6, 172.0e6),
    "uhf_300": (315.0e6, 330.0e6, 345.0e6),
    "uhf_amateur": (421.0e6, 433.92e6, 446.0e6, 449.0e6),
    "uhf_business": (451.0e6, 456.0e6, 462.5625e6, 467.5625e6),
    "ism_900": (903.0e6, 915.0e6, 921.0e6, 927.0e6),
}


@dataclass(frozen=True)
class SpectrumMetrics:
    power_mean: float
    power_median: float
    peak_to_median_db: float
    occupied_bin_ratio: float
    spectral_flatness: float
    occupancy_score: float


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dc_correct(samples: np.ndarray) -> np.ndarray:
    values = np.asarray(samples, dtype=np.complex128)
    return values - np.mean(values)


def spectrum_metrics(samples: np.ndarray) -> SpectrumMetrics:
    """Return robust survey metrics without asserting a semantic class."""
    corrected = dc_correct(samples)
    if corrected.size < 32:
        raise ValueError("at least 32 IQ samples are required")
    windowed = corrected * np.hanning(corrected.size)
    power = np.abs(corrected) ** 2
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(windowed))) ** 2
    eps = np.finfo(np.float64).tiny
    median = float(np.median(spectrum) + eps)
    peak_to_median_db = float(10.0 * np.log10((np.max(spectrum) + eps) / median))
    occupied = float(np.mean(spectrum > median * (10.0 ** (10.0 / 10.0))))
    flatness = float(np.exp(np.mean(np.log(spectrum + eps))) / np.mean(spectrum + eps))
    # Larger scores mean stronger/narrower spectral structure. Power is omitted
    # because tuner gains are not calibrated and cannot be compared as dBm.
    score = peak_to_median_db + 40.0 * occupied + 10.0 * (1.0 - flatness)
    return SpectrumMetrics(
        power_mean=float(np.mean(power)),
        power_median=float(np.median(power)),
        peak_to_median_db=peak_to_median_db,
        occupied_bin_ratio=occupied,
        spectral_flatness=flatness,
        occupancy_score=float(score),
    )


def parse_gain(value: str) -> str | float:
    return "auto" if value.lower() == "auto" else float(value)


def interleaved_u8_to_complex(raw: bytes) -> np.ndarray:
    values = np.frombuffer(raw, dtype=np.uint8)
    if values.size % 2:
        raise ValueError("rtl_sdr returned an odd number of I/Q bytes")
    normalized = (values.astype(np.float32) - 127.5) / 127.5
    return (normalized[0::2] + 1j * normalized[1::2]).astype(np.complex64)


def read_samples_cli(
    center_frequency_hz: float, gain: str | float, count: int, sample_rate: int
) -> tuple[np.ndarray, str | float, str]:
    """Acquire through the native rtl_sdr program.

    The Python wrapper available on the tested V4 stack either requires an
    unavailable dithering symbol (0.5.0) or segfaults during acquisition
    (0.3.0).  The vendor-compatible native CLI passed the zero-loss smoke test,
    making it the safer evidence path.
    """
    discard = min(32_768, count)
    total = count + discard
    command = [
        "rtl_sdr",
        "-f",
        str(int(center_frequency_hz)),
        "-s",
        str(int(sample_rate)),
        "-n",
        str(int(total)),
    ]
    if gain != "auto":
        command.extend(["-g", str(float(gain))])
    command.append("-")
    result = None
    last_error = None
    recovery_notes: list[str] = []
    for _attempt in range(2):
        try:
            result = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                check=True, timeout=15,
            )
            break
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            last_error = exc
            # Repeated native opens can leave the V4 USB interface responsive
            # to enumeration but stalled on reads. Reset only the verified SDR
            # VID:PID, then retry once. The event is retained in metadata.
            reset = subprocess.run(
                ["sudo", "-n", "usbreset", "0bda:2838"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10,
                check=False,
            )
            recovery_notes.append(
                f"rtl_sdr attempt failed ({type(exc).__name__}); usbreset exit={reset.returncode}: "
                + reset.stdout.decode("utf-8", errors="replace").strip()
            )
            time.sleep(2)
    if result is None:
        raise RuntimeError(f"rtl_sdr failed twice at {int(center_frequency_hz)} Hz") from last_error
    samples = interleaved_u8_to_complex(result.stdout)
    if samples.size != total:
        raise RuntimeError(f"rtl_sdr returned {samples.size} samples; expected {total}")
    diagnostic = result.stderr.decode("utf-8", errors="replace")
    if recovery_notes:
        diagnostic = "\n".join(recovery_notes) + "\n" + diagnostic
    match = re.search(r"Tuner gain set to ([0-9.]+) dB", diagnostic)
    actual_gain: str | float = float(match.group(1)) if match else "automatic"
    return samples[discard:], actual_gain, diagnostic


def select_candidates(survey: Iterable[dict], per_band: int) -> list[dict]:
    rows = list(survey)
    selected: list[dict] = []
    for band in BANDS_HZ:
        ranked = sorted(
            (row for row in rows if row["band"] == band),
            key=lambda row: (row["metrics"]["occupancy_score"], row["center_frequency_hz"]),
        )
        selected.extend(ranked[:per_band])
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--antenna-description", required=True)
    parser.add_argument("--hardware-description", required=True)
    parser.add_argument("--serial", default="unknown")
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--survey-seconds", type=float, default=DEFAULT_SURVEY_SECONDS)
    parser.add_argument("--capture-seconds", type=float, default=DEFAULT_CAPTURE_SECONDS)
    parser.add_argument("--per-band", type=int, default=2)
    parser.add_argument("--gains", nargs="+", default=list(DEFAULT_GAINS))
    args = parser.parse_args()

    if args.per_band < 1:
        parser.error("--per-band must be at least 1")
    if args.survey_seconds <= 0 or args.capture_seconds <= 0:
        parser.error("capture durations must be positive")

    repo_root = Path(__file__).resolve().parents[2]
    session_id = str(uuid.uuid4())
    session_started = utc_now()
    session_dir = args.output_root / f"session-{session_started[:19].replace(':', '')}-{session_id[:8]}"
    observations_dir = session_dir / "observations"
    observations_dir.mkdir(parents=True, exist_ok=False)

    survey_count = max(32, round(args.sample_rate * args.survey_seconds))
    capture_count = max(32, round(args.sample_rate * args.capture_seconds))
    gains = [parse_gain(value) for value in args.gains]
    survey_rows: list[dict] = []
    observation_rows: list[dict] = []

    for band, frequencies in BANDS_HZ.items():
        for frequency in frequencies:
            print(f"survey {band} {frequency / 1e6:.6f} MHz", flush=True)
            started = utc_now()
            samples, actual_gain, _ = read_samples_cli(frequency, "auto", survey_count, args.sample_rate)
            survey_rows.append(
                {
                    "band": band,
                    "center_frequency_hz": int(frequency),
                    "gain_requested": "auto",
                    "gain_reported": actual_gain,
                    "captured_at_utc": started,
                    "sample_count": int(samples.size),
                    "metrics": asdict(spectrum_metrics(samples)),
                }
            )

    selected = select_candidates(survey_rows, args.per_band)
    for candidate in selected:
        for gain in gains:
            frequency = candidate["center_frequency_hz"]
            print(f"capture {candidate['band']} {frequency / 1e6:.6f} MHz gain={gain}", flush=True)
            captured_at = utc_now()
            samples, actual_gain, diagnostic = read_samples_cli(frequency, gain, capture_count, args.sample_rate)
            metrics = spectrum_metrics(samples)
            gain_slug = str(gain).replace(".", "p")
            filename = f"{candidate['band']}__{frequency}hz__gain-{gain_slug}.npz"
            path = observations_dir / filename
            np.savez_compressed(
                path,
                iq=samples,
                center_frequency_hz=np.int64(frequency),
                sample_rate_hz=np.int64(args.sample_rate),
                session_id=np.array(session_id),
            )
            observation_rows.append(
                {
                    "path": str(path.relative_to(session_dir)).replace("\\", "/"),
                    "sha256": sha256_file(path),
                    "semantic_label": None,
                    "selection": "lowest within-band survey occupancy score; not a noise label",
                    "capture_backend": "rtl_sdr CLI",
                    "driver_diagnostic": " | ".join(line for line in diagnostic.splitlines() if line.strip()),
                    "band": candidate["band"],
                    "center_frequency_hz": frequency,
                    "sample_rate_hz": args.sample_rate,
                    "gain_requested": gain,
                    "gain_reported": actual_gain,
                    "captured_at_utc": captured_at,
                    "duration_seconds": float(args.capture_seconds),
                    "sample_count": int(samples.size),
                    "raw_iq_mean_real": float(np.real(samples).mean(dtype=np.float64)),
                    "raw_iq_mean_imag": float(np.imag(samples).mean(dtype=np.float64)),
                    "metrics_after_dc_correction": asdict(metrics),
                }
            )

    manifest = {
        "schema_version": "qex-v3-live-capture-1",
        "session_id": session_id,
        "session_started_utc": session_started,
        "session_finished_utc": utc_now(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "hardware_description": args.hardware_description,
        "device_serial": args.serial,
        "antenna_description": args.antenna_description,
        "git_revision": git_revision(repo_root),
        "sample_rate_hz": args.sample_rate,
        "survey_seconds": args.survey_seconds,
        "capture_seconds": args.capture_seconds,
        "candidate_selection": {
            "method": "lowest occupancy score within each predefined band",
            "per_band": args.per_band,
            "warning": "Low measured occupancy is not evidence of a universal or labeled noise class.",
        },
        "survey": survey_rows,
        "observations": observation_rows,
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"session_dir": str(session_dir), "observations": len(observation_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

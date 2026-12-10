# Unlabeled Nova / RTL-SDR Live Check

## Scope

Two complete sessions were captured on the Indiedroid Nova with the RTL-SDR
Blog V4 on July 22-23, 2026 UTC. Each session contains 48 half-second
observations: eight bands, two survey-selected frequencies per band, and auto,
20 dB, and 40 dB gain settings. Candidate selection used measured occupancy;
it did not create semantic labels and did not call low-occupancy spectrum
`noise`.

The two complete manifests are preserved locally. Incomplete retry directories
on Nova have no manifest and are excluded. The native `rtl_sdr` path was used
because PyRTLSDR 0.5 expected a missing symbol and PyRTLSDR 0.3 segfaulted during
acquisition on this host. A bounded USB reset was used only after a capture
timeout. The V4 separately sustained 1.024 MSPS with zero reported sample loss.

## Results and boundary

> **Pre-release precision audit (December 2026):** The preserved July 2026
> `live_evaluation_report.json` below is retained untouched for transparency,
> but its classifier-derived screening counts (`96/96` outside 3-sigma and
> `86.667%` / `39/45` forced-choice agreement) are **invalidated as RF domain
> shift evidence** until re-evaluated on Nova. V2's `StandardScaler` was fitted
> on `complex128` DC-subtracted captures (`scale ~ 7.3e-18` on `i_mean` and
> `q_mean`), whereas the July live script ran DC subtraction in `complex64`
> (`~1e-8` float32 rounding residuals), inflating z-scores to `7.57e6` through
> `2.09e9` sigma across all 96 rows (`58/96` rows tripped only those two
> features) while also logging 102 scikit-learn `1.8.0`-vs-`1.9.0` unpickling
> warnings. Both `evaluate_live_capture.py` and
> `capture_multiband_background.py` have been fixed to promote IQ to
> `complex128` before DC removal (verified by `tests/test_live_evaluation.py`).
> The raw `.npz` captures remain on Nova only, so the two 8-band survey
> manifests and hardware telemetry stay valid while classifier repeatability
> awaits a clean Nova rerun.

- Sessions: 2
- Observations: 96 (8 bands x 2 survey frequencies x 3 gains per session; raw
  survey telemetry valid)
- Preserved July JSON (tainted by `complex64`/`complex128` precision mismatch
  and sklearn 1.8.0-vs-1.9.0 warnings; do not cite as domain-shift proof):
  45 matched groups, 39 matching forced predictions (`86.667%`), `96/96`
  outside marginal 3-sigma, mean max vote fraction `71.854%` and `73.375%`

This is not an accuracy result: semantic ground truth is null for every row.
The marginal 3-sigma check is a set of univariate screening bounds, not a
validated multivariate out-of-distribution detector. Every observation crossed
at least one such bound, and the seven-class model cannot abstain. Agreement
shows short-term repeatability of forced choices, not that the choices are
correct. The report also records
scikit-learn model-persistence warnings because the public artifact was created
with 1.8.0 and inspected under the pinned 1.9.0 evaluation environment. No live
classification should be treated as valid until a version-matched artifact,
domain-rejection rule, and independently labeled multi-session captures exist.

## Artifacts

- `experiments/qex_v3/live_capture/live_evaluation_report.json`
- two `session-*.manifest.json` files in the same local directory
- raw `.npz` observations retained on Nova only
- `capture_multiband_background.py` and `evaluate_live_capture.py`

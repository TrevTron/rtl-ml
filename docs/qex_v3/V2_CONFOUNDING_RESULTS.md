# V2 Confounding, Ablation, and Calibration Results

Experiment: `experiments/qex_v3/v2_audit/evaluation_report.json`

Code revision: `972eb184aa300ee5ae3250e040f50a8896433b51`

Dataset revision: `8287277741055f51a6eb16d941b3069c8daa3cda`
(800/800 files verified by LFS SHA-256)

## What reproduced

The unchanged public pipeline and an explicit metadata-timestamp split both
score 155/160 (96.875%). The same five errors occur. The number is therefore
reproducible for the V2 capture campaign and is not caused by accidental
filesystem ordering on the Nova copy.

## What the V2 data cannot establish

All 800 samples were recorded in a roughly 67-minute period on 2026-03-26. APRS,
FRS/GMRS, ISM sensors, NOAA weather, pager, and the 145 MHz background class each
have only one inferred capture session and one RF center frequency. FM has two
time blocks and five center frequencies, but 100 of its 200 captures are from
98.7 MHz. A per-class grouped session holdout is impossible. V2 therefore does
not establish cross-day, cross-receiver, cross-location, cross-transmitter, or
frequency-invariant generalization.

## Frequency and context controls

- A Random Forest given **center frequency only** scores 100% on the same
  timestamp holdout. This is a property of the label/frequency design; center
  frequency is not explicitly included in the 17-feature extractor.
- Within the FM class, the 17 features identify which of the five station
  frequencies produced a capture with 100% mean accuracy in five-fold
  stratified cross-validation. The vector therefore retains station,
  frequency-position, receiver, or session information; V2 cannot isolate
  which source dominates.
- Translating held-out baseband I/Q by +100 kHz lowers accuracy from 96.875% to
  78.75%; +200 kHz lowers it to 74.375%. A -200 kHz translation yields 93.125%.
  This shows sensitivity to within-capture spectral position and asymmetry. It
  is not equivalent to retuning the receiver into another RF band.
- Multiplying held-out amplitudes by 0.75 or 1.25 lowers accuracy to 73.125% and
  73.75%; factors of 0.5 and 2.0 lower it to 55.0% and 42.5%. The model is highly
  gain/power-distribution sensitive.

## Feature ablations

| Variant | Accuracy | Interpretation |
|---|---:|---|
| All 17 | 96.875% | Published feature set |
| FFT only | 95.0% | Frequency-domain statistics alone nearly reproduce the result |
| Phase only | 92.5% | Phase-derived statistics are also strongly class/context-specific |
| Power only | 87.5% | Power/gain information carries substantial label information |
| I/Q only | 78.75% | Component statistics remain predictive |
| Bandwidth only | 53.125% | One bandwidth ratio is insufficient but far above seven-class chance |
| Drop FFT | 95.625% | No single category is solely responsible |
| Drop phase | 95.625% | No single category is solely responsible |

Permutation importance on this holdout ranks `phase_diff_std` first. The result
does not prove that the five observed errors arise from similar physical
modulations; feature importance is associative and the capture variables remain
confounded.

## Calibration

The uncalibrated forest has 5.175% ten-bin expected calibration error (ECE),
mean confidence 93.125%, and log loss 0.102 on the 160-sample holdout. Five-fold
sigmoid calibration raises accuracy slightly to 97.5% but worsens ECE to 7.064%
and log loss to 0.146. The small, single-campaign dataset does not support a
claim of calibrated uncertainty. V3 should call the existing output a Random
Forest vote fraction or model score, not a validated probability.

## Defensible V2 claim

> On 800 captures recorded with one receiver during one local capture campaign,
> a 17-feature Random Forest classified seven preselected service/context labels
> with 155/160 accuracy on a per-class timestamp holdout. Because most labels
> map to one frequency and one session, this result does not demonstrate
> frequency-invariant modulation recognition or independent-session
> generalization.

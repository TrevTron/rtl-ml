# RTL-ML Dataset Card (V3 Audit Revision)

Companion code and audit release: [TrevTron/rtl-ml (`v3.0-audit`)](https://github.com/TrevTron/rtl-ml/releases/tag/v3.0-audit)
Full technical audit writeup: [What My 96.9% RTL-SDR Classifier Actually Learned](https://unland.dev/blog/rtl-sdr-machine-learning-audit)

## Dataset summary

This dataset contains 800 RTL-SDR I/Q captures recorded with one receiver in
one local campaign on 2026-03-26. The targets are seven service/capture-context
labels at preselected RF center frequencies; they are not general modulation
labels. All public LFS objects were verified byte-for-byte against dataset
revision `8287277741055f51a6eb16d941b3069c8daa3cda` (800/800 files,
6,573,686,000 bytes).

| Label | Center frequencies | Captures | Inferred capture sessions |
|---|---|---:|---:|
| APRS | 144.39 MHz | 100 | 1 |
| FM broadcast | 88.5, 93.3, 98.7, 101.1, 105.7 MHz | 200 | 2 |
| FRS/GMRS | 462.5625 MHz | 100 | 1 |
| ISM sensors | 433.92 MHz | 100 | 1 |
| NOAA weather context | 162.4 MHz | 100 | 1 |
| 145 MHz background context | 145.0 MHz | 100 | 1 |
| Pager context | 152.84 MHz | 100 | 1 |

The directory name `noise` is retained for compatibility with the published
V2 files. It means only the observed 145 MHz background context. It must not be
interpreted as a universal RF-noise class.

## Intended uses

- reproduce the V2 feature-extraction and Random Forest experiment;
- study confounding, robustness, feature ablations, and edge deployment;
- teach auditable dataset and model-evaluation practices.

## Out-of-scope uses

- frequency-invariant automatic modulation recognition;
- claims about unseen receivers, locations, days, antennas, transmitters, or
  RF bands;
- operational, emergency, enforcement, or safety decisions;
- treating model vote fractions as calibrated probabilities.

## Baseline and limitations

An explicit per-class timestamp split yields 155/160 correct (96.875%), matching
the unchanged public script. This is a within-campaign result. Six labels have
one frequency and one inferred session, so a per-class session-group holdout is
impossible. Center frequency alone perfectly predicts the labels on this design,
and the 17 features perfectly predict the five FM station frequencies in
five-fold cross-validation. Gain/amplitude and baseband-shift stress tests also
show substantial sensitivity.

RadioML 2018.01A provides an independent modulation-label check: the public 17
features score 37.826% across all 24 classes and 26 SNR levels on a fixed split
(4.167% chance). A separately versioned combined 66-feature candidate reaches
48.458% with the same Random Forest. Across an exploratory search whose model
families ultimately reused the same test partition, the highest observed score
was 48.953% with LightGBM. That score is not an untouched final-model estimate,
and 76.634% applies only to the SNR >= 10 dB slice. See
`docs/qex_v3/RADIOML2018_RESULTS.md`.

## Metadata improvements for future captures

Future releases should use immutable session IDs and record UTC time, receiver
serial, driver revision, antenna description, center frequency, sample rate,
requested/reported gain, location granularity, capture duration, validation
method, and file hash. Background observations should be multi-band and
multi-gain, remain unlabeled until validated, and be split by complete session.

# RTL-ML: Auditable RF Context Classification on ARM

> **V3 is the current revision (December 2026).** It reproduces the original
> 155/160 result, narrows what that number demonstrates, and adds confounding
> tests, an exploratory RadioML 2018.01A benchmark, evidence manifests, a
> `complex128` live-evaluation precision fix, and release-safety gates. The
> original V2 baseline and March 2026 article remain available as historical
> context. Read the full walkthrough in
> [What My 96.9% RTL-SDR Classifier Actually Learned](https://unland.dev/blog/rtl-sdr-machine-learning-audit)
> or inspect the tagged [v3.0-audit release](https://github.com/TrevTron/rtl-ml/releases/tag/v3.0-audit).

RTL-ML is a receive-only experiment in classifying radio **service/capture
contexts at preselected frequencies** from RTL-SDR I/Q samples with compact,
handcrafted features and a Random Forest. It runs locally on an ARM single-board
computer without a GPU or cloud inference.

The central V2 result is reproducible: 155 of 160 held-out captures (96.875%)
were classified correctly. That number describes one receiver, one local
capture campaign, seven service/context labels, and the frequencies listed
below. It is not evidence of frequency-invariant automatic modulation
recognition or independent-session generalization.

## What was measured

| V2 label | Center frequency or frequencies | Captures | Timestamp-holdout result |
|---|---:|---:|---:|
| FM broadcast | 88.5, 93.3, 98.7, 101.1, 105.7 MHz | 200 | 40/40 |
| NOAA weather context | 162.4 MHz | 100 | 20/20 |
| APRS context | 144.39 MHz | 100 | 20/20 |
| 145 MHz background context | 145.0 MHz | 100 | 20/20 |
| ISM sensor context | 433.92 MHz | 100 | 20/20 |
| FRS/GMRS context | 462.5625 MHz | 100 | 17/20 |
| Pager context | 152.84 MHz | 100 | 18/20 |

All 800 captures were recorded in about 67 minutes on 2026-03-26. Six labels
have one inferred session and one center frequency; FM has two time blocks and
five center frequencies. A center-frequency-only control scores 100% on this
label design, even though center frequency is not an explicit model feature.
The 17 extracted values also predict the five FM station frequencies with 100%
cross-validation accuracy. Receiver, transmitter, frequency, and session are
therefore confounded in V2.

## Exploratory independent benchmark

The QEX V3 audit evaluates the same method on RadioML 2018.01A. The deterministic
subset contains all 24 modulation classes and all 26 SNR levels. Every
class/SNR cell contributes 96 fixed training offsets from the first 3,072
examples and 32 fixed test offsets from the final 1,024 examples (59,904 train,
19,968 test; zero index overlap). Each script used training-only validation,
but multiple feature and model families were ultimately evaluated on the same
fixed test partition. These are therefore exploratory comparisons, not an
untouched pre-registered final-model estimate.

| Method | Features/parameters | Overall accuracy | Macro F1 | SNR >= 0 dB | SNR >= 10 dB | Permuted labels |
|---|---:|---:|---:|---:|---:|---:|
| Public Random Forest | 17 | 37.826% | 38.016% | 54.134% | 58.736% | 4.127% |
| RF normalized candidate | 49 | 44.126% | 45.158% | 66.113% | 71.046% | 4.147% |
| RF combined candidate | 66 | 48.458% | 48.561% | 70.614% | 75.604% | 4.107% |
| Extra Trees, training-only selection | 66 | 48.798% | 48.936% | 70.939% | 75.971% | 3.996% |
| LightGBM, training-only selection | 66 | **48.953%** | **49.857%** | **71.175%** | **76.634%** | **4.162%** |
| Multiscale Extra Trees | 164 | 48.723% | 48.764% | 70.776% | 75.438% | 3.856% |
| Compact raw-IQ CNN | 91,288 | 34.105% | 33.082% | 48.014% | 49.396% | 3.956% |
| Standard raw-IQ CNN | 530,072 | 44.927% | 45.176% | 66.382% | 70.526% | 4.377% |

Chance accuracy is 4.167%. The highest observed all-SNR score is 48.953%; it is
not an unbiased final-model estimate or a state-of-the-art AMR claim. RadioML
is a historical synthetic/channel dataset with known caveats; DeepSig
recommends real over-the-air data for new work. The 21.45 GB benchmark file is
not redistributed here and was verified as SHA-256
`e3dd0bef66a3426959ee66a1709a8c0a95d4f8395d18aaf6f1214bdbc763bd38`.

## Why the V2 score is narrow

The original 17 values summarize absolute power, FFT magnitude, I/Q component
statistics, phase, phase differences, and a thresholded bandwidth ratio. They
do not receive center frequency directly, but they retain information about
gain, spectral position, transmitter, receiver state, and session:

- shifting test IQ by +100 kHz reduces V2 accuracy to 78.75%; +200 kHz gives
  74.375%;
- multiplying amplitude by 0.75 or 1.25 reduces accuracy to 73.125% and
  73.75%; factors of 0.5 and 2.0 give 55.0% and 42.5%;
- FFT-only features give 95.0%, phase-only 92.5%, and power-only 87.5% on the
  same campaign holdout;
- a session-grouped holdout cannot be constructed for six of the seven labels.

The five V2 errors (three FRS/GMRS predicted as ISM sensors and two pager
captures predicted as APRS) are observations. Any physical explanation for
them remains a hypothesis until tested with controlled transmitters or decoded
ground truth.

## Hardware path verified in V3

The audit used an RTL-SDR Blog V4 with the Rafael Micro R828D tuner and serial
`00000001`, connected to a dedicated ARM Nova host. A bounded stream test at
1.024 MSPS reported zero samples lost. The exact public training run completed
on the Nova in 157 seconds.

The V4 requires a compatible RTL-SDR Blog `librtlsdr` build. PyRTLSDR 0.5.0
expects a dithering symbol absent from the tested driver fork; 0.3.0 imports but
was not reliable for repeated V4 acquisition. Live evidence therefore uses the
native `rtl_sdr` recorder and records any targeted USB recovery in its session
manifest. A pre-release audit also caught a `complex64` versus `complex128`
DC-subtraction precision bug in the July 2026 live evaluation JSON; both
`evaluate_live_capture.py` and `capture_multiband_background.py` now promote IQ
to `complex128` before DC removal (covered by unit tests), and the preserved
July JSON is documented as tainted pending a Nova rerun.

## Setup

On Debian/Ubuntu ARM64:

```bash
git clone https://github.com/TrevTron/rtl-ml.git
cd rtl-ml

# Install the RTL-SDR Blog V4 driver first, then isolate Python dependencies.
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Confirm that the receiver streams without loss.
timeout 12 rtl_test -s 1024000
```

The stock V2 capture path is retained for reproducibility. New studies should
not extend its `noise` directory as though one 145 MHz location were a universal
class. Use the QEX capture protocol instead:

```bash
python experiments/qex_v3/capture_multiband_background.py \
  --output-root experiments/qex_v3/live_capture \
  --antenna-description "document-the-actual-antenna" \
  --hardware-description "RTL-SDR Blog V4 / R828D" \
  --serial 00000001
```

The protocol surveys eight bands, selects low-occupancy candidates within each
band, records automatic/20/40 dB gain observations, and assigns no semantic
label. Low measured occupancy is not treated as proof of noise.

## Reproduce the V2 audit

The public dataset is hosted separately at
[TrevTron/rtl-ml-dataset](https://huggingface.co/datasets/TrevTron/rtl-ml-dataset).
After placing it at `datasets_validated/`:

```bash
python src/train_validated.py
python -m pytest -q
python experiments/qex_v3/evaluate_v2_dataset.py \
  --dataset datasets_validated \
  --output-dir experiments/qex_v3/v2_audit
```

The audit bundle records dataset revision
`8287277741055f51a6eb16d941b3069c8daa3cda`, all 800 LFS hashes, exact split
memberships, environment versions, seeds, logs, and metrics.

## Reproduce the external benchmark

Obtain RadioML 2018.01A under its own license and place its HDF5 file, license,
and class list under `datasets/radioml2018.01a/`. Then run:

```bash
python experiments/qex_v3/radioml2018_benchmark.py \
  --hdf5 datasets/radioml2018.01a/GOLD_XYZ_OSC.0001_1024.hdf5 \
  --classes datasets/radioml2018.01a/classes.txt \
  --output-dir experiments/qex_v3/radioml2018_combined66 \
  --feature-set combined66
```

Dataset files and trained artifacts are ignored by Git. Do not redistribute
RadioML under this repository's MIT license.

## Model interpretation

A Random Forest trains many decision trees on randomized views of the training
data. Each tree votes for a class, and the forest chooses the largest vote
share. The reported live score is therefore a **model vote fraction**, not a
calibrated probability that the label is true. On the small V2 holdout,
post-hoc sigmoid calibration worsened both ten-bin calibration error and log
loss.

## Evidence index

- `docs/qex_v3/V2_CONFOUNDING_RESULTS.md` - splits, controls, ablations,
  perturbations, and calibration
- `docs/qex_v3/RADIOML2018_RESULTS.md` - external benchmark design and results
- `docs/qex_v3/LIVE_CAPTURE_RESULTS.md` - independent unlabeled receiver checks
  and the pre-release `complex64`/`complex128` precision audit
- `docs/qex_v3/REVIEWER_EVIDENCE_MATRIX.md` - every audit concern mapped to a
  result and revision action
- `docs/qex_v3/LITERATURE_CONTEXT.md` - primary references and scope boundary

## License and safety

Repository code is MIT licensed. External datasets retain their own licenses.
RTL-ML is receive-only; comply with local laws and do not use predictions as a
substitute for decoding, authorization, emergency information, or operational
radio decisions.

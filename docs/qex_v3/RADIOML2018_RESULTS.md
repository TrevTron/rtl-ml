# RadioML 2018.01A External Benchmark

## Dataset and fixed protocol

The historical DeepSig RadioML 2018.01A HDF5 was obtained from the
`Katherinezml/RML2018.01A` mirror at revision
`61b7380d05fb9174aaa430115d35af3b1b429ccb`. Its SHA-256 is
`e3dd0bef66a3426959ee66a1709a8c0a95d4f8395d18aaf6f1214bdbc763bd38`.
The file is 21.45 GB and contains 2,555,904 examples, 24 modulation classes,
26 SNR levels (-20 through 30 dB), and 4,096 examples per class/SNR cell. It is
ignored by git and is not redistributed.

Each cell contributes 96 fixed training offsets in [0, 3071] and 32 fixed test
offsets in [3072, 4095]: 59,904 train and 19,968 test examples, with zero index
overlap. Model variants are selected on 9,984 deterministic validation rows
inside the training partition. The locked test is evaluated only after
selection in each selection script. Seed 42 and chance accuracy (4.167%) are
fixed throughout.

## Exploratory results

Each script used validation rows drawn only from its training partition.
However, the feature families and model families below were developed
sequentially and ultimately evaluated on the same fixed test partition. The
table is therefore an exploratory model-search record. The highest observed
score is not an untouched, pre-registered final-model estimate.

| Method | Features/parameters | Overall accuracy | Macro F1 | SNR >= 0 dB | SNR >= 10 dB | Permuted labels |
|---|---:|---:|---:|---:|---:|---:|
| Public Random Forest | 17 | 37.826% | 38.016% | 54.134% | 58.736% | 4.127% |
| RF normalized candidate | 49 | 44.126% | 45.158% | 66.113% | 71.046% | 4.147% |
| RF combined candidate | 66 | 48.458% | 48.561% | 70.614% | 75.604% | 4.107% |
| Extra Trees, training-only selection | 66 | 48.798% | 48.936% | 70.939% | 75.971% | 3.996% |
| **LightGBM, training-only selection** | **66** | **48.953%** | **49.857%** | **71.175%** | **76.634%** | **4.162%** |
| Multiscale Extra Trees | 164 | 48.723% | 48.764% | 70.776% | 75.438% | 3.856% |
| Compact raw-IQ CNN (91k) | 91,288 | 34.105% | 33.082% | 48.014% | 49.396% | 3.956% |
| Standard raw-IQ CNN | 530,072 | 44.927% | 45.176% | 66.382% | 70.526% | 4.377% |

The highest observed all-SNR result is 48.953%. The 76.634% figure applies only
to the SNR >= 10 dB slice and must never be presented as overall accuracy. The
boosted model improves the 66-feature Random Forest by only 0.495 percentage
points. Expanding to 164 descriptors and two raw-IQ CNNs did not improve the
observed overall result. These negative results are retained.

## Interpretation

The public features carry modulation information above chance, but the external
result does not support a broad high-accuracy AMR claim. The 66-feature family
is useful above 0 dB, while examples below -10 dB remain near chance. The V2
96.875% score is therefore a result within seven preselected local
service/capture contexts, not evidence of 96.875% modulation recognition.

RadioML is historical synthetic/channel-varied evidence, not a substitute for
multi-session over-the-air ground truth. DeepSig documents errata and recommends
real over-the-air data for new work. The benchmark is best used as an
independent feature probe and a reproducible lower bound.

## Reproducible artifacts

- `radioml2018_public17`, `radioml2018_v3`, and `radioml2018_combined66`
- `radioml2018_model_selection` and `radioml2018_model_selection_multiscale164`
- `radioml2018_lightgbm66`
- `radioml2018_cnn_compact91k` and `radioml2018_cnn`
- `radioml2018_benchmark.py`, `radioml2018_model_selection.py`,
  `radioml2018_lightgbm.py`, and `radioml2018_cnn.py`
- `src/signal_features_v3.py` and `src/signal_features_v4.py`

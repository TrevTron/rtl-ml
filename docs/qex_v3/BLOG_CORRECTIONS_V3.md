# Live Article Correction Draft

Local draft only. The live article was inspected but not changed.

## Replace the headline claim

Use: "Classifying Local RF Service Contexts on an ARM Computer with RTL-SDR and
a Random Forest."

Avoid presenting the seven V2 labels as general modulation recognition. The
model distinguishes preselected local service/capture contexts, most tied to a
single center frequency and capture session.

## Replace the accuracy paragraph

Use: "The unchanged pipeline reproduced 155/160 correct (96.875%) on a
per-class timestamp holdout from 800 captures recorded with one receiver during
one roughly 67-minute campaign. Because six labels map to one frequency and one
inferred session, this is a within-campaign result and does not establish
frequency-invariant or independent-session generalization."

## Replace the background-class description

Use: "The V2 `noise` directory contains observations made at 145 MHz. That is a
single local background context, not a universal noise class. The V3 protocol
instead surveys eight bands at three gain settings and leaves low-occupancy
captures semantically unlabeled."

## Replace the error explanation

Use: "The five observed errors were three FRS/GMRS captures predicted as ISM
sensors and two pager captures predicted as APRS. Similar burst or phase
statistics are possible explanations, not established causes; the current
dataset cannot isolate modulation from receiver, frequency, transmitter, and
session effects."

## Add the exploratory independent benchmark

Use: "On a deterministic RadioML 2018.01A subset covering all 24 modulation
classes and 26 SNR levels, the published 17 features achieved 37.826% overall
accuracy (4.167% chance) and 58.736% for SNR >= 10 dB. A 66-feature Random
Forest reached 48.458% overall and 75.604% at SNR >= 10 dB. Across the complete
exploratory table, the highest observed result was 48.953% overall and 76.634%
at SNR >= 10 dB. Each script used training-only validation, but multiple model
families ultimately touched the same test partition, so 48.953% is not an
untouched final-model estimate. These results show modulation-relevant
information while placing the 96.875% local-context result in its proper
scope."

## Rename live score

Use "Random Forest vote fraction" or "model score" instead of "confidence" or
"probability." Sigmoid calibration on the small V2 holdout worsened both ECE
and log loss.

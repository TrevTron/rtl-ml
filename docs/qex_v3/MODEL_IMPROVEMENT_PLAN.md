# RTL-ML Model Improvement Plan

## Direct answer

The current classifier can be retrained and plausibly improved, but the useful
next input is new independently labeled RF data, not more tuning against the
existing V2 test partition. The current 800-file campaign is too confounded by
frequency, session, transmitter, receiver state, and gain to prove that another
round of fitting learned better signal structure.

Thinking Machines Lab's Tinker is an optional future lane, not a direct trainer
for the current scikit-learn Random Forest. Tinker currently provides LoRA
fine-tuning for supported open-weight language and vision-language models. It
does not update arbitrary scikit-learn estimators or serve as a generic raw-I/Q
training backend.

Official references:

- https://tinker-docs.thinkingmachines.ai/
- https://tinker-docs.thinkingmachines.ai/tinker/quickstart/
- https://thinkingmachines.ai/tinker/

## Lane A: improve the actual RTL-ML classifier

1. Freeze the V2 and RadioML results as historical/exploratory baselines.
2. Define the target before collecting: local service-context classification,
   modulation recognition, or protocol identification. These are different
   tasks and should not share one vague label set.
3. Capture new data across days, independent sessions, multiple gains,
   multiple frequencies or transmitters per class, antenna placements, and at
   least one second receiver if available.
4. Retain label receipts. Use decoder output, known broadcast identity, or a
   controlled and authorized transmitter. A spectrogram or previous model
   prediction cannot label the new data.
5. Assign session, transmitter, frequency, receiver, and location-group IDs
   before any model fitting.
6. Freeze group-disjoint train, validation, and test partitions before model
   comparison. Keep the final test partition untouched until one model and one
   rejection rule have been selected.
7. Compare the existing 17-feature Random Forest with:
   - an amplitude-normalized feature baseline;
   - Extra Trees and LightGBM;
   - a compact 1-D raw-I/Q CNN;
   - a compact spectrogram CNN if the task genuinely benefits from images.
8. Evaluate overall and per-class recall, macro F1, calibration, per-SNR
   performance, and complete confusion matrices.
9. Add a separately validated abstention or rejection system. Candidate
   methods include class-conditional Mahalanobis distance, isolation forests,
   or an explicitly trained unknown/background class. Marginal 3-sigma bounds
   alone are not a validated multivariate detector.
10. Report the full search table and keep one final test estimate untouched.

## Lane B: use Tinker as a separate experiment

Tinker could fine-tune a supported vision-language model on spectrogram images
plus structured prompts, or fine-tune a language model on decoder receipts,
metadata, and explanation tasks. That might produce a useful radio-analysis
assistant, but it would be a different model and a different article claim.

If this lane is tested:

1. Use only independently labeled examples.
2. Split by complete RF session/transmitter groups before converting samples
   to images or prompts.
3. Keep the Tinker/VLM result separate from the ARM Random Forest result.
4. Compare against a small conventional spectrogram CNN; a large VLM should
   earn its added cost and complexity.
5. Measure whether downloaded LoRA weights can be served within the intended
   hardware and latency budget.
6. Treat the cloud fine-tuning service, supported base model, LoRA rank,
   tokenizer/rendering pipeline, and checkpoint as part of the reproducibility
   manifest.

## Recommended sequence

The highest-value order is:

1. new ground-truthed multi-session captures;
2. frozen group-disjoint split;
3. classical and compact neural baselines;
4. validated rejection;
5. optional Tinker VLM experiment.

This sequence can improve the classifier and the evidence at the same time.
Starting with Tinker before repairing the dataset design would produce a more
powerful model trained on the same confounding.

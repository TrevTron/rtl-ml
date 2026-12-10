# QEX V3 Experiment Bundle

This directory contains revision evidence that is separate from the published
V2 pipeline. Every experiment must record the Git commit, dataset revision,
environment, split definition, random seed, metrics, and output hashes.

- `baseline_public/`: exact unchanged V2 baseline reproduction
- `verify_hf_dataset.py`: read-only comparison of all local samples to Hugging
  Face LFS SHA-256 metadata

No experiment result in this directory is approved for publication until the
reviewer-to-evidence matrix and manuscript claims are reconciled.

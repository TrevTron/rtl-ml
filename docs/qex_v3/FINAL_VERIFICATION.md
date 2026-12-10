# QEX V3 Final Verification

Verified locally on July 27, 2026 (America/Los_Angeles).

## Outcome

- The isolated `qex-v3` worktree is based on public commit
  `972eb184aa300ee5ae3250e040f50a8896433b51`.
- The original checkout remains separate at
  `038def6825938589951145b8b13aa472c86495cd`.
- The earlier local V3 commit containing unpublished manuscript files and
  private contact data was removed from the branch history with a mixed reset;
  the private working files were preserved locally and are ignored.
- Public V2 baseline reproduction remains 155/160 (96.875%) in 157 seconds on
  the IndieDroid Nova.
- Dataset verification matched all 800 public Hugging Face LFS identities and
  6,573,686,000 total bytes.
- The external RadioML model search is reported as exploratory. The complete
  eight-row table is retained; 48.953% is the highest observed all-SNR test
  score, not an untouched pre-registered final estimate.
- Two unlabeled live sessions produced 96 observations. All 96 crossed at
  least one marginal V2 3-sigma feature bound; this is not a validated
  multivariate out-of-distribution detector and no live accuracy is claimed.

## Submission package

- The text-first Word assembly kit contains the fact-checked editorial source,
  four copyable tables, ordered Figure 1-10 callouts and captions, exact
  reproducibility links, the model-improvement plan, and a submission checklist.
- Figures 1-8 are the original spectrogram/waterfall evidence, regenerated as
  24-bit RGB files with 300-DPI metadata.
- Figure 9 is a complete standalone 155/160 confusion matrix with raster and
  vector forms.
- Figure 10 is one authorized CrowView receive-setup photograph. It uses only
  deterministic crop, exposure, white-balance, contrast, color, sharpness,
  resampling, and DPI adjustments. Two generative cleanup attempts were
  rejected because they altered documentary details and are not packaged.
- The current QEX guide's AI-authorship restriction is called out at the start
  of the assembly kit. Trevor will personally rewrite the narrative before
  submission.
- No PDF is required or generated in this handoff.
- The manuscript-free private evidence ZIP has SHA-256
  `63b8b1fccf2b8b2e0d422755c3e6c0847d3fc90cdd1c78efaadbde17767ce669`.

## Checks

- `pytest -q`: 22 passed.
- Publication claim gate: 6 files passed.
- Public-release manuscript/PII gate: passed.
- Python compilation: passed.
- Git whitespace checks: passed.
- Ten primary raster figures: RGB and approximately 300 DPI.
- Figure callouts: 1 through 10 in first-use order.
- Body word count excluding tables: 3,558; tables: 4; captions: 10.

## Nova isolation

- On July 27, Tailscale showed `debian-nova` connected. The Windows SSH socket
  path was blocked locally, so the live audit used Tailscale's browser SSH
  console and the `research-hub` Raspberry Pi as a verified jump path.
- `runner-comms-health.timer`, `runner-comms-n8n-staged`,
  `automation-hub-bridge`, `runner-comms-status-api`, `docker.service`,
  `docker.socket`, and `containerd.service` are inactive and disabled until
  explicitly restored. `runner-comms-health.service` is static and inactive.
- No related enabled timer, Python/Node/container/radio process, or checked
  workload listener remains. Only SSH listens on the checked ports.
- The RTL2838 device is present at `/dev/bus/usb/005/005`, and no process holds
  that device node.

## External-action boundary

No push, release, public article edit, Hugging Face update, email, submission,
dataset deletion, or Nova service restart occurred. Publication artifacts
remain local and require Trevor's explicit approval before any external write.

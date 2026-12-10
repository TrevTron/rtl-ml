# QEX Reviewer-to-Evidence Matrix

**Verified** means the named artifact exists and passed its check. **Blocked by
V2 design** means only new, independently labeled captures can answer the
question. **Approval only** means local work is complete but no public action is
authorized.

| ID | Reviewer concern | Evidence and result | Consequence | Status |
|---|---|---|---|---|
| R1-01 | Service/context labels were described like modulation classes | Source audit plus 24-class RadioML comparison; highest observed exploratory all-SNR result 48.953% | Frame V2 as local service/capture-context identification | Verified |
| R1-02 | Prior work was missing | Azzouz/Nandi, Breiman, O'Shea 2016/2017, DeepSig context recorded | Related-work and task-difference sections added | Verified |
| R1-03 | Frequency leakage/confounding | Center-frequency-only model 100%; five FM frequencies predicted from 17 features at 100% CV; +200 kHz shift gives 74.375% | No no-leakage or frequency-invariance claim | Verified |
| R1-04 | Retuning may classify band/context rather than modulation | Six V2 labels have one frequency; grouped frequency holdout impossible | Requires multi-frequency/transmitter labeled recapture | Blocked by V2 design |
| R1-05 | 145 MHz is not universal noise | Two multi-band/multi-gain sessions; no automatic semantic labels | Rename as 145 MHz background context | Verified |
| R1-06 | 800 examples may memorize one campaign | All captures span about 67 minutes; six labels have one inferred session | Qualify 96.875% by campaign; future group holdouts required | Verified |
| R1-07 | Physical explanations for five errors are hypotheses | Ablations do not isolate physical causes | Claims rewritten as hypotheses | Verified |
| R1-08 | Independent benchmark required | 24 classes x 26 SNRs, fixed 59,904/19,968 split, zero overlap, permuted controls near chance | Report 48.953% as the highest observed exploratory score and 76.634% only at >=10 dB | Verified |
| R1-09 | Preserve ARM/RTL-SDR engineering value | R828D/V4 identity, 1.024 MSPS zero-loss test, 157 s baseline, bounded USB recovery | Deployment contribution retained with exact caveats | Verified |
| R2-01 | Feature selection underexplained | Canonical 17-feature audit, normalized 49, multiscale 164, invariance tests, ablations | Feature table and negative expansions documented | Verified |
| R2-02 | Features encode capture context | Frequency and amplitude/baseband perturbation controls | Treat features as associative measurements | Verified |
| R2-03 | Random Forest needs explanation | Exact 100-tree baseline, vote-fraction terminology, Breiman reference | Do not call vote fraction calibrated confidence | Verified |
| R2-04 | Hardware/firmware is strongest contribution | Driver, stream, capture retry, dependency and runtime evidence | Manuscript rebalanced toward reproducible engineering | Verified |
| SYS-01 | Public surfaces may drift | Local claim-gate script and tests cover README, drafts, benchmark report, live report, and publishing gate | Gate must pass before any approved publication step | Verified |
| SYS-02 | Results need traceability | 800/800 LFS hashes verified; RadioML SHA, split indices, seeds, environments and reports preserved | Every headline number maps to an artifact | Verified |
| LIVE-01 | Repeated live choices could be mistaken for accuracy | 86.667% agreement, but 96/96 rows cross at least one marginal 3-sigma feature bound and have no labels | Report forced-choice agreement only; do not claim validated multivariate OOD detection | Verified |
| LIVE-02 | Model artifact/environment mismatch | Public pickle emits sklearn 1.8.0 to 1.9.0 warnings | Block operational claims; require matched retraining/version gate | Verified |
| R3-01 | V1 opening claims no real signal existed | Decoder checks produced no verified decodes; no retained evidence proves absence of RF energy | Say the captures were unusable for the claimed labels | Verified |
| R3-02 | RTL-SDR V4 price and driver wording is outdated | Official V4 EOL notice, current store status, current V4 guide, and Osmocom V4 patch | Scope driver failure to the audited V1 distro environment; omit fixed price | Verified |
| R3-03 | Marginal 3-sigma result was overstated | Live report records 96/96 crossing at least one univariate bound | Use "outside at least one marginal 3-sigma feature bound" | Verified |
| R3-04 | RadioML model search reused one test partition | Full eight-row model table and per-script training-only validation records | Label the search exploratory; do not present 48.953% as untouched | Verified |
| R3-05 | QEX package and figure order incomplete | Current QEX guide plus text-first Word assembly kit; Figures 1-10 packaged separately at 300 DPI and called out in order | Keep figures at manuscript end and supply the separate primary files | Verified |
| R3-06 | Figure 9 split across manuscript pages | Standalone 300-DPI Figure 9 and vector PDF generated from the 155/160 matrix | Remove the body confusion-matrix table and use the complete standalone figure | Verified |
| R3-07 | Reproducibility links were vague | Exact GitHub commit and Hugging Face revision URLs; private supplement SHA-256 manifest | Do not invent a public V3 permalink before approved sanitized release | Verified |
| R3-08 | Previous qex-v3 commit contained unpublished manuscript and PII | Branch reset to public base; private output is gitignored; public-release gate and local pre-push block | Only public-safe audit code, reports, and documentation may enter the replacement commit | Verified |
| PUB-01 | Revision could be published prematurely | No push, email, dataset deletion, article edit, or dataset-card publication occurred | Trevor must approve every external write | Approval only |

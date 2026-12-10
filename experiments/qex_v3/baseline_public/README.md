# Public V2 Baseline Reproduction

The unchanged public pipeline at commit
`972eb184aa300ee5ae3250e040f50a8896433b51` was run on the IndieDroid Nova
against the preserved 800-file Hugging Face dataset on 2026-07-22.

## Result

- Random Forest: **155/160 (96.9%)**
- Reproduced confusions: 3 FRS/GMRS predicted as ISM sensors; 2 pager
  captures predicted as APRS
- Runtime: 157 seconds
- Environment and resulting model hash: `manifest.txt`
- Complete unedited console output: `run.log`

## Important qualification

This reproduces the reported number, not the public "no data leakage" claim.
`src/train_validated.py` calls `os.listdir()` without sorting or parsing the
metadata timestamps before taking the first 80% of each class. The claimed
temporal split therefore depends on filesystem enumeration order. V3 evaluates
an explicit timestamp-sorted split, capture-session grouping, feature
ablations, frequency sensitivity, and calibration separately.

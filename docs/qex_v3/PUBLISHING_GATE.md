# Local Publishing Gate

No push, article edit, dataset-card update, email, or submission is authorized by
this file. Before any later approved public action:

1. Run `python experiments/qex_v3/claim_gate.py` and the full test suite.
2. Confirm all headline numbers against their JSON reports.
3. Keep 96.875% scoped to the single V2 service/context campaign.
4. Keep 76.634% scoped to the RadioML SNR >= 10 dB slice; 48.953% is the
   highest observed exploratory all-SNR score, not an untouched final estimate.
5. Do not call 145 MHz a universal noise class.
6. Do not call a maximum tree-vote fraction calibrated confidence.
7. Do not report unlabeled live captures as accuracy.
8. Treat the public pickle's sklearn version warning as an operational blocker.
9. Do not call a marginal 3-sigma bound check a validated multivariate
   out-of-distribution detector or say it proves a sample is outside the
   training domain.
10. Do not claim V1 recordings contained no RF signal; say decoder checks
    produced no verified decodes and the recordings were unusable for the
    claimed labels.
11. Keep the unpublished manuscript, email address, phone number, and postal
    address out of every public Git release.
12. Require Trevor's explicit approval for every external write.

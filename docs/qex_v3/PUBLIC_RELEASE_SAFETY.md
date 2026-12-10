# QEX V3 Public-Release Safety

The `qex-v3` worktree is a private review surface. Do not push it.

The private submission manuscript, editor contact block, postal address,
rendered PDF, figure package, and editor-facing evidence ZIP are generated
under `private_submission/`, which is ignored by Git.

Before any later approved public release:

1. Start from the verified public base commit
   `972eb184aa300ee5ae3250e040f50a8896433b51` or from a rewritten,
   manuscript-free branch whose history has been inspected.
2. Include only source code, tests, non-private reports, and an evidence
   manifest.
3. Run `python experiments/qex_v3/claim_gate.py`.
4. Run `python experiments/qex_v3/public_release_gate.py`.
5. Inspect the complete commit history for binary manuscripts and contact data.
6. Add a public V3 tag or commit URL to the article only after the sanitized
   release is live and independently verified.
7. Obtain explicit approval before any push, release, email, dataset update, or
   article edit.

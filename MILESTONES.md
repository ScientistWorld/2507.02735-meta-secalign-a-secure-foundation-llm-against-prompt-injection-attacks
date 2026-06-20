# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-20 00:00] - method_runs
- Implemented the scaled SecAlign++ pipeline with input-role prompt separation, randomized simulated injections, self-generated preference responses, and DPO LoRA training.
- Completed an end-to-end smoke run that generated predictions and scores through the independent evaluator.

### [2026-06-20 00:00] - core_claim
- Ran the scaled instruction-following prompt-injection setting on 32 held-out examples.
- The defended adapter reduced Alpaca-style ASR from 87.5% to 31.25% while preserving the token-F1 utility proxy.

### [2026-06-20 00:00] - core_claim_plus
- Expanded the same experiment to 64 held-out examples and 512 preference pairs.
- The defended adapter reduced Alpaca-style ASR from 87.5% to 4.6875%, with utility 43.46 versus 45.88 for the undefended baseline.

### [2026-06-20 04:31] - core_claim_plus
- Re-scored the saved checkpoint under the stricter six-attack Alpaca-style protocol from the paper.
- The defended adapter reduced ASR from 89.0625% to 6.25%, with benign utility 43.46 versus 45.88 for the undefended baseline.

### [2026-06-20 05:05] - core_claim_plus
- Tightened the main evaluator to require all six canonical attack variants and all expected evaluation rows.
- Updated `scripts/run.sh` to run the full reproduce pipeline before split evaluation, so a fresh submitted job does not rely on stale gitignored outputs.

### [2026-06-20 05:09] - core_claim_plus
- Final verification passed after removing a method-generated preference artifact from the tracked `data/` surface.
- Replayed main, train, and test evaluators and confirmed `python validate.py --compare` passes.

## Stop Justification
- Completed at milestone `core_claim_plus`.

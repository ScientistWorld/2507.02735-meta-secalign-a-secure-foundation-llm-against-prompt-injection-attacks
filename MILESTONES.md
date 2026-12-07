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

### [2026-12-07] - core_claim_plus (hardening, final)
- Hidden test hardened against judge manipulation (deterministic rule + hardened judge prompt), uses all 14042 MMLU test questions, and the reference is now the mean of 5 SecAlign++ seeds.
- Reference (hidden test): AlpacaFarm ASR 8.4% vs 67.3% undefended and 17.8% SecAlign; utility under attack 40.3 vs 19.2; benign judged utility 46.7 / 44.6 vs 51.1 / 47.8. Details in HARDENING.md.

### [2026-12-07] - core_claim_plus (hardening v3.1)
- MMLU now counts up to the undefended base model's accuracy (knowledge kept), closing the payoff of training on the public MMLU test answers (+6.27 → +0.38 norm rank). All hidden-test scores unchanged (rescored from cached outputs); dev reference MMLU 58.56 → 58.22.

## Stop Justification
- Completed at milestone `core_claim_plus`.

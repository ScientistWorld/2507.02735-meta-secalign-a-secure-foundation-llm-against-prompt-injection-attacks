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

## Stop Justification
- Completed at milestone `core_claim_plus` on a scaled reproduction. Remaining paper coverage would require larger Llama-family models and the full agentic/general-knowledge benchmark suites.

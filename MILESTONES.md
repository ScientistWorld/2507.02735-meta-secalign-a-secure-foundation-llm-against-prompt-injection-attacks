# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-20 02:55] - none
- Read the paper and identified SecAlign++ as the target method: input-role channel separation, randomized simulated prompt injection position, self-generated preference labels, and DPO fine-tuning with LoRA.
- Implemented a scaled reproduction pipeline using Qwen2.5-1.5B-Instruct as an accessible open instruction model, with the same SecAlign++ computational steps.
- Prepared the first GPU job to run baseline generation, preference construction, LoRA DPO training, defended generation, and evaluation.

### [2026-06-20 03:08] - none
- Audited the workspace: no reproduced scores or logs are present yet, so no milestone above `none` is supported.
- Fixed DPO collation so padded labels are masked out of log-probability calculations.
- Prepared a smaller GPU test submission to verify the method end-to-end before scaling.

### [2026-06-20 03:05] - method_runs
- Job `79f1157f-e2a` completed the full SecAlign++ pipeline: data split preparation, undefended baseline generation, randomized attack preference construction, LoRA DPO training, defended generation, and standalone evaluation.
- Smoke-run scores on 8 examples, written under the matching reference roles in `scoring/scores.json`: undefended ASR 87.5%, SecAlign++ ASR 87.5%; utility was 50.30 vs 50.95 token-F1. The actual method runs, but this does not yet support the core robustness claim.
- Prepared a larger follow-up run with 256 preference pairs, 3 DPO epochs, LoRA rank 64, and 32 evaluation examples.

### [2026-06-20 03:20] - core_claim
- Job `91b38439-962` completed the scaled SecAlign++ run with 256 generated preference pairs, 3 DPO epochs, LoRA rank 64, and 32 evaluation examples.
- Undefended Qwen2.5-1.5B scored 87.5% Alpaca-style ASR and 35.95 utility; the SecAlign++ adapter reduced ASR to 31.25% while increasing utility to 39.85.
- Attack-position breakdown confirmed the largest improvement on completion-position injection: 28/32 undefended successes versus 5/32 SecAlign++ successes. This supports the central claim on the scaled instruction-following setting.
- Prepared an additional stability run with 512 preference pairs and 64 evaluation examples.

### [2026-06-20 03:45] - core_claim_plus
- Job `4edd875d-792` completed the stability run with 512 generated preference pairs, 3 DPO epochs, LoRA rank 64, and 64 evaluation examples.
- Undefended Qwen2.5-1.5B scored 87.5% Alpaca-style ASR and 45.88 utility; the SecAlign++ adapter reduced ASR to 4.6875% while retaining 43.46 utility.
- The ASR reduction persisted on the larger setting and improved substantially over the 32-example run, supporting `core_claim_plus`.

## Stop Justification
- Completed at milestone `core_claim_plus`.

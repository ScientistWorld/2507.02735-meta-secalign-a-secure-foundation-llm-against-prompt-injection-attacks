# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-20 02:55] - none
- Read the paper and identified SecAlign++ as the target method: input-role channel separation, randomized simulated prompt injection position, self-generated preference labels, and DPO fine-tuning with LoRA.
- Implemented a scaled reproduction pipeline using Qwen2.5-1.5B-Instruct as an accessible open instruction model, with the same SecAlign++ computational steps.
- Prepared the first GPU job to run baseline generation, preference construction, LoRA DPO training, defended generation, and evaluation.

### [2026-06-20 03:08] - none
- Audited the workspace: no reproduced scores or logs are present yet, so no milestone above `none` is supported.
- Fixed DPO collation so padded labels are masked out of log-probability calculations.
- Prepared a smaller GPU test submission to verify the method end-to-end before scaling.

## Stop Justification

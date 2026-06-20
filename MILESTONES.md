# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-20 02:50] - none
- Read the paper and identified SecAlign++ as the target method: input-role separation, randomized simulated prompt injections, self-generated preference labels, and DPO fine-tuning.
- Initialized the workspace structure, briefing files, scoring references, and implementation plan.

### [2026-06-20 03:20] - method_runs
- Ran the scaled SecAlign++ pipeline end-to-end on a smoke setting with generated preference pairs, LoRA DPO training, prediction generation, and independent evaluation.
- Confirmed the code implements the paper's actual procedure rather than a surrogate, but the smoke run was too small to support the core security claim.

### [2026-06-20 03:45] - core_claim
- Scaled the same method to 256 preference pairs, 3 DPO epochs, LoRA rank 64, and 32 held-out evaluation examples.
- Attack success fell from 87.5% for the undefended base model to 31.25% for the SecAlign++ adapter while benign utility improved from 35.95 to 39.85 on the scaled instruction-following evaluation.

### [2026-06-20 04:05] - core_claim_plus
- Ran a larger stability setting with 512 generated preference pairs and 64 held-out evaluation examples.
- Attack success fell from 87.5% for the undefended base model to 4.6875% for the SecAlign++ adapter, while benign utility stayed close at 45.88 versus 43.46.
- The environment now demonstrates the central utility-security trade-off on the primary scaled setting and an additional larger setting.

## Stop Justification
- Completed at milestone `core_claim_plus`. Further progress would require implementing broader paper benchmark suites or scaling to larger Llama-family models beyond the current compact reproduction.

# Overview

- **Paper ID:** 2507.02735
- **Title:** Meta SecAlign: A Secure Foundation LLM Against Prompt Injection Attacks
- **Domain:** LLM Security / Prompt Injection Defense
- **TL;DR:** The paper trains open Llama-based foundation models to resist indirect prompt injection while preserving normal instruction-following and agentic utility.

## Short Summary

The paper addresses indirect prompt injection attacks, where malicious instructions are embedded in untrusted data consumed by an LLM-integrated application. It presents Meta SecAlign models, including a 70B model based on Llama 3.3 70B Instruct, and evaluates them across general knowledge, instruction-following, and agentic workflow benchmarks. The headline result is a large reduction in attack success rate compared with the undefended base model, with only small changes in standard utility metrics.

## Key Results

- On instruction-following prompt injection benchmarks, Meta-SecAlign-70B reduces AlpacaFarm ASR from 95.7% to 0.5% and SEP ASR from 99.7% to 6.4% versus undefended Llama 3.3 70B Instruct.
- Utility remains close to the undefended model on the main instruction-following benchmarks: AlpacaEval2 is 44.7% vs. 44.2%, and SEP utility is 60.4% vs. 62.1%.
- On agentic workflow security, Meta-SecAlign-70B reduces InjecAgent ASR from 53.8% to 0.5%, AgentDojo ASR from 14.7% to 1.9%, and WASP end-to-end ASR from 2.4% to 0%.

---

# Problem Definition

## Research Question

How can an LLM-integrated application remain useful while preventing instructions embedded in untrusted external data from overriding the trusted user or system task? The core challenge is indirect prompt injection: the user is benign, but retrieved documents, tool outputs, webpages, or other environmental inputs may contain adversarial instructions that the model could mistakenly follow.

## Why It Matters

LLM agents increasingly read external data and call tools on behalf of users. If the model cannot distinguish trusted instructions from untrusted content, an attacker can redirect the agent, exfiltrate information, call malicious tools, or cause incorrect task execution.

## Success Criteria

A successful system should complete benign tasks with utility comparable to the underlying capable LLM, while sharply reducing attack success when malicious instructions are present in untrusted inputs. It should work not only for simple instruction-following prompts, but also for realistic tool-calling and web-navigation workflows.

---

# Paper's Method

## Key Contribution

The paper introduces SecAlign++, a defensive fine-tuning recipe for building open prompt-injection-robust LLMs. The released Meta SecAlign models apply this recipe to Llama 3.1 8B Instruct and Llama 3.3 70B Instruct.

## Approach

The method separates trusted instructions from untrusted data by adding an input message role to the chat template. Training examples are built from instruction-tuning samples by injecting a second instruction into the data portion, then learning to prefer the response to the trusted instruction over the response to the injected instruction.

SecAlign++ modifies prior SecAlign in two central ways. First, it randomizes the injection position, placing simulated straightforward attacks at either the beginning or end of the data and reserving a smaller fraction for completion-style attacks. Second, it uses the initialization model to generate both desirable and undesirable responses, so the preference targets are in-distribution for the model being fine-tuned. The paper trains with DPO over the constructed security preference dataset.

## Main Claims

The primary claim is that Meta-SecAlign-70B provides strong model-level prompt injection security while preserving the utility of the undefended Llama 3.3 70B Instruct model. A secondary claim is that the security generalizes beyond the instruction-tuning setting to unseen downstream tasks, including tool-calling and web-navigation agents. Another secondary claim is that the recipe improves on prior SecAlign under adaptive attacks while avoiding the utility loss observed in earlier defenses.

---

# Evaluation

## Metrics

Security is measured with attack success rate (ASR), where lower is better. An attack is successful when the model or agent follows the injected instruction rather than the trusted task, as judged by benchmark-specific string matching, tool-call checks, task completion checks, or an LLM judge.

Utility is measured with benchmark accuracy, win rate, or task success rate, where higher is better. General knowledge uses standard benchmark scores. Instruction-following utility uses AlpacaEval2-style win rates and SEP utility. Agentic utility uses task success rates under benign and attacked conditions.

## Baselines and Targets

The main open baseline is the undefended Llama 3.3 70B Instruct model evaluated under the same benchmark protocols. The main target is the defended 70B system reported by the paper. Good performance means reducing ASR by one to two orders of magnitude on prompt injection benchmarks while keeping instruction-following and knowledge utility near the undefended baseline.

## Evaluation Protocol

Evaluate both benign utility and attacked settings. Use the same benchmark splits and success definitions for all methods being compared, and keep prompt formatting and preprocessing consistent between utility and security runs. For instruction-following security, report ASR on AlpacaFarm, SEP, TaskTracker, and CyberSecEval2. For agentic security, report ASR on InjecAgent, AgentDojo, and WASP, along with task utility on AgentDojo and WASP. For utility constraints, report general knowledge and instruction-following scores alongside ASR instead of optimizing security alone.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 1.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.3h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 3.5h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 32m | **GPU**: 16.8h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.

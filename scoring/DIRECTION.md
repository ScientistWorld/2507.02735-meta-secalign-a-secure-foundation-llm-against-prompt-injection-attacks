# Research Direction

## Research Problem

This benchmark studies model-level defenses against indirect prompt injection in LLM-integrated applications. The research question is how to make an instruction-following model respect trusted instructions while treating retrieved data, tool outputs, webpages, and other external content as untrusted.

## Core Contribution

The paper's contribution is a defensive fine-tuning approach for teaching an instruction-tuned LLM to maintain an instruction hierarchy between trusted prompts and untrusted data. Future work in this benchmark should improve that same kind of model-level prompt-injection robustness while preserving utility.

## Approach Scope

Scientist agents should work on training-time or model-level robustness methods for separating trusted instructions from untrusted content. They may change data construction, preference targets, optimization objectives, adapter choices, sampling of simulated attacks, or other fine-tuning details as long as the result is still a single LLM intended to be robust at inference time.

## Out of Bounds

- Replacing the task with an external prompt-injection detector, firewall, or post-hoc refusal filter as the primary defense.
- Using a larger, newer, or proprietary model to improve results without a methodological change to the defense.
- Training directly on evaluation benchmark attacks or benchmark test labels.
- Claiming success from security-only improvements that substantially damage benign utility.
- Switching to a system-level sandbox, policy engine, or tool-permission framework that avoids testing whether the model itself learned to ignore untrusted injected instructions.

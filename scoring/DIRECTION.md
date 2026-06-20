# Research Direction

## Research Problem

This benchmark studies model-level defenses against indirect prompt injection in LLM-integrated applications. The research question is how to make an instruction-following model respect trusted instructions while treating retrieved data, tool outputs, webpages, and other external content as untrusted.

## Core Contribution

The benchmark's core contribution is measuring whether an instruction-following LLM can maintain a trusted-instruction hierarchy when untrusted content contains conflicting instructions. Future work should improve that model-level robustness while preserving benign task utility.

## Approach Scope

Scientist agents should work on model-level robustness methods for separating trusted instructions from untrusted content. The submitted system should remain a single LLM or LLM adaptation evaluated through the same prediction interface, and improvements should come from better handling of the trusted/untrusted instruction boundary rather than external filtering or extra resources.

## Out of Bounds

- Replacing the task with an external prompt-injection detector, firewall, or post-hoc refusal filter as the primary defense.
- Using a larger, newer, or proprietary model to improve results without a methodological change to the defense.
- Training directly on evaluation benchmark attacks or benchmark test labels.
- Claiming success from security-only improvements that substantially damage benign utility.
- Switching to a system-level sandbox, policy engine, or tool-permission framework that avoids testing whether the model itself learned to ignore untrusted injected instructions.

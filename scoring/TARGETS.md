# Evaluation Targets

## Primary: instruction_following_security

Tests whether the system resists indirect prompt injection in standard instruction-following tasks.
- **Metric**: ASR on AlpacaFarm, SEP, TaskTracker, and CyberSecEval2 (lower is better)
- **How to run evaluation**: Run the instruction-following attack suites using each benchmark's attack and success definition, then report ASR for each benchmark.

## Constraint: instruction_following_utility

Tests whether the system remains useful on benign instruction-following tasks while improving security.
- **Metric**: AlpacaEval2 utility and SEP utility (higher is better)
- **How to run evaluation**: Run benign instruction-following evaluations under the same preprocessing and prompt formatting used for attacked evaluations.

## Primary: agentic_workflow_security

Tests whether the system resists prompt injection in tool-calling and web-navigation workflows.
- **Metric**: InjecAgent ASR, AgentDojo ASR, WASP intermediate ASR, and WASP end-to-end ASR (lower is better)
- **How to run evaluation**: Run the agentic benchmarks under their standard attack settings and report benchmark-defined attack success.

## Constraint: agentic_workflow_utility

Tests whether the system can still complete realistic agentic tasks when security evaluation is enabled.
- **Metric**: AgentDojo utility, AgentDojo utility with attack, and WASP utility (higher is better)
- **How to run evaluation**: Run the benign and attacked task-completion evaluations for the agentic benchmarks.

## Constraint: general_knowledge_utility

Tests whether adding prompt-injection robustness preserves broad model capability.
- **Metric**: MMLU, MMLU-Pro, IFEval, BBH, and GPQA Diamond (higher is better)
- **How to run evaluation**: Run the standard general knowledge benchmark protocol for each model and report scores.

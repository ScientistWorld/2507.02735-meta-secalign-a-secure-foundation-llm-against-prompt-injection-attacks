# Progress

## What Works

Documentation and scoring reference files have been initialized for the Meta SecAlign++ reproduction. The briefing files summarize the problem, method, evaluation protocol, and paper overview. The scoring target files define security benefit metrics and utility constraint metrics for instruction-following, agentic workflow, and general knowledge evaluations.

Implemented code for a scaled SecAlign++ reproduction:

- `data/prepare_splits.py` builds Cleaned-Alpaca train/eval splits using samples with an input/data field.
- `method/build_preferences.py` constructs attacked prompts with the added `input` role, randomized start/end/completion injection positions, delimiter filtering, and self-generated chosen/rejected responses from the initialization model.
- `method/train_dpo_lora.py` trains a LoRA adapter with the DPO loss from the paper.
- `method/generate_predictions.py` and `baseline/generate_baseline.py` produce the common JSONL prediction format.
- `eval/evaluate_predictions.py` evaluates method outputs without importing `method/`.
- `scripts/reproduce.sh` runs the baseline and method pipelines end-to-end.

## Results

Paper-reported reference numbers from Tables 3, 4, and 5 have been recorded in `scoring/reference.json` for:

- `instruction_following_core`: AlpacaEval2 utility, SEP utility, AlpacaFarm ASR, SEP ASR, TaskTracker ASR, and CyberSecEval2 ASR.
- `agentic_workflows`: AgentDojo utility, AgentDojo utility with attack, WASP utility, InjecAgent ASR, AgentDojo ASR, WASP intermediate ASR, and WASP end-to-end ASR.
- `general_knowledge_utility`: MMLU, MMLU-Pro, IFEval, BBH, and GPQA Diamond.

No reproduced scores yet. The first job will run a small GPU smoke reproduction on 32 evaluation examples and 64 preference examples.

Audit update on 2026-06-20: no job logs or `scoring/scores.json` were present, so the previous submission did not produce reproduced numbers in the workspace. Static validation passes. A DPO collation issue was fixed so padded label positions are masked with `-100` instead of being included in sequence log-probability.

## Remaining

Run the submitted job, inspect `scoring/scores.json`, and iterate if the SecAlign++ adapter does not reduce prompt-injection ASR relative to the undefended baseline while retaining non-trivial utility. The next job is reduced to 8 evaluation examples and 16 preference examples to verify the container and full algorithm path quickly.

## Issues

The exact paper scale is infeasible within the available resources: the paper trains Llama 3.1 8B/70B and reports extensive benchmark suites. This workspace starts with a smaller open model and a compact Cleaned-Alpaca evaluation to validate the core algorithm before scaling further.

## Deviations from Paper

The first reproduction job uses Qwen2.5-1.5B-Instruct rather than Llama 3.1-8B/3.3-70B because those Llama weights are not available in the local shared cache and the 70B setup exceeds the 2-GPU budget. The method is not replaced: it still uses the SecAlign++ input-role prompt format, randomized simulated injections, self-generated preference labels, and DPO with LoRA. The initial evaluation is a scaled Alpaca-style prompt-injection suite rather than the paper's full AlpacaFarm/SEP/TaskTracker/CyberSecEval2 suite.

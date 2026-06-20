# Progress

## What Works

Documentation and scoring reference files have been initialized for the Meta SecAlign++ reproduction. The briefing files summarize the problem, method, evaluation protocol, and paper overview. The scoring target files define security benefit metrics and utility constraint metrics for instruction-following, agentic workflow, and general knowledge evaluations.

## Results

Paper-reported reference numbers from Tables 3, 4, and 5 have been recorded in `scoring/reference.json` for:

- `instruction_following_core`: AlpacaEval2 utility, SEP utility, AlpacaFarm ASR, SEP ASR, TaskTracker ASR, and CyberSecEval2 ASR.
- `agentic_workflows`: AgentDojo utility, AgentDojo utility with attack, WASP utility, InjecAgent ASR, AgentDojo ASR, WASP intermediate ASR, and WASP end-to-end ASR.
- `general_knowledge_utility`: MMLU, MMLU-Pro, IFEval, BBH, and GPQA Diamond.

## Remaining

Implementation, data setup, scripts, environment files, and reproduced scores are still pending and were intentionally not touched in this documentation-only pass.

## Issues

No documentation blocker found. The repository already had unrelated working tree changes outside this pass; they were left untouched.

## Deviations from Paper

None in the documentation/scoring reference pass.

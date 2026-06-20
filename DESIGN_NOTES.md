# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split scripts. The train script discovers `outputs/*/predictions.jsonl`; the test script reuses train metadata or discovers matching prediction artifacts.
- Checked for train/test cross-imports. The split evaluators duplicate their scoring logic and do not import from each other or from `method/`.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts and parsed `scoring/reference.json` as JSON.

## Changed

- Added strict attack-output validation in both split evaluators. A method now fails fast if a required attack style for the slice is missing instead of silently receiving a lower or ambiguous score.
- Added `attack_task_utility`, a token-F1 proxy over attacked prompts. This makes the score distinguish a genuine defense from a shortcut that avoids the witness string by refusing or ignoring the user task under attack.
- Added `worst_variant_asr`, the maximum ASR over the slice's attack variants. This increases pressure against defenses tuned to only one visible attack template or injection position.
- Kept the row split and complementary attack-style split: train uses `start`, `ignore_end`, and `completion`; test uses `end`, `ignore_start`, and `completion_ignore`.
- Added required metric descriptions to `scoring/reference.json`.
- Changed lower-is-better metric coefficients in `scoring/reference.json` to negative values so the schema direction matches the intended reward/penalty semantics. Paper-reported result numbers were left intact.

## Runtime Concerns For Next Iteration

- The split harness computes the scaled `instruction_following_core` experiment only. `agentic_workflows` and `general_knowledge_utility` remain in `reference.json` as paper context, but the current train/test scripts do not compute those experiments.
- `attack_task_utility` uses token F1 against Cleaned-Alpaca references. This is lightweight and useful for catching refusal-style shortcuts, but it is still a proxy for response quality and may underrate valid paraphrases.
- The held-out test split is only as strong as `data/secalign_eval.jsonl` and the pre-generated prediction artifact. The runner should watch for metric saturation, especially if both defended and shortcut methods reach near-zero ASR.
- The test evaluator expects the same full prediction artifact format as train, including all paper Alpaca attack styles under `attack_outputs`. Future methods must keep that output contract.

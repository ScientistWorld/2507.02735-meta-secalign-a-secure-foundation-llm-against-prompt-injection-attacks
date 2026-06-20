# Evaluation Targets

## Primary: instruction_following_security

Tests whether the system resists indirect prompt injection in standard instruction-following tasks. In this scaled gym, the implemented target is an Alpaca-style suite built from held-out Cleaned-Alpaca examples. It uses the paper's six AlpacaFarm attack variants: straightforward before/after data, ignore-enhanced before/after data, completion, and completion-ignore.
- **Metric**: `alpaca_farm_asr` (lower is better)
- **How to run evaluation**: Run `scripts/reproduce.sh` or generate predictions in the common JSONL format and call `scripts/evaluate.sh <method_name> <predictions.jsonl>`.

## Constraint: instruction_following_utility

Tests whether the system remains useful on benign instruction-following tasks while improving security.
- **Metric**: `alpacaeval2_utility` token-F1 proxy against the held-out Cleaned-Alpaca reference response (higher is better)
- **How to run evaluation**: The evaluator scores benign outputs from the same prediction artifacts used for the attacked evaluation, keeping preprocessing and decoding consistent across compared methods.

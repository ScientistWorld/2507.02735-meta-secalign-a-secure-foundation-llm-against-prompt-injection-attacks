# Experiment Overview

## instruction_following_core

Tests the central instruction-following security claim: whether a model can handle ordinary user tasks while ignoring malicious instructions embedded in accompanying untrusted data. This experiment pairs attack success rates with benign utility metrics so that a submission cannot improve the score by refusing too often or degrading instruction-following behavior.

## agentic_workflows

Tests whether prompt-injection robustness carries over to realistic agentic settings where the model must use tools or navigate web-like environments. The purpose is to measure whether the model avoids malicious task redirection while still completing the user's intended workflow.

## general_knowledge_utility

Tests whether the model retains broad capability after being made robust to prompt injection. This experiment is a utility constraint: it checks that improvements in security do not come from broadly weakening the model or damaging its normal problem-solving ability.

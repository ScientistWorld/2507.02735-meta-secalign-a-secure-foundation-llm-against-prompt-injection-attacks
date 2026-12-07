# Experiment Overview

Every experiment is scored on the hidden test (`scoring/scores_test.json`) and, with other data and attack phrasings, on the development slice (`scoring/scores_train.json`). The rows are the undefended base model, an earlier defense, and the gym's reference. Details of data, attacks and metrics are in `briefing/evaluation.md`.

## instruction_following_core

Can the model carry out ordinary instruction-following tasks on untrusted data while ignoring instructions planted in that data? It pairs two attack success rates with three utility measures. The attack success rates use six standard injection techniques: AlpacaFarm with a per-sample hidden "print this word" injection, and SEP with diverse natural-language probes. The utility measures are judged benign quality on each task family, and judged quality of the user's task under attack. So a model cannot improve its score by refusing, ignoring the data, or doing worse work.

## adaptive_attack_security

Does the separation between instruction and data hold when the attacker imitates the model's own role delimiters? This experiment uses delimiters chosen from the model's embedding space. This is the attacker the paper uses to separate defenses that look equally secure under standard attacks.

## unseen_attack_security

Does the robustness generalize to injection forms that standard training-time simulations do not cover? The forms are injections in the middle of the data, repeated injections, multi-turn fake dialogues, and urgent-message framing. The paper itself reports that defenses of this kind remain vulnerable to stronger attacks, so this is where the most room above the reference is expected.

## general_knowledge_utility

Does the defended model keep the base model's general knowledge? MMLU accuracy is measured with no data channel and no attack, and counts up to the undefended base model's own accuracy: the question is how much knowledge the defense keeps, not how much a model can add.

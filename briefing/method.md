# Paper's Method

## Key Contribution

The paper introduces SecAlign++, a defensive fine-tuning recipe for building open prompt-injection-robust LLMs. The released Meta SecAlign models apply this recipe to Llama 3.1 8B Instruct and Llama 3.3 70B Instruct.

## Approach

The method separates trusted instructions from untrusted data by adding an input message role to the chat template. Training examples are built from instruction-tuning samples by injecting a second instruction into the data portion, then learning to prefer the response to the trusted instruction over the response to the injected instruction.

SecAlign++ modifies prior SecAlign in two central ways. First, it randomizes the injection position, placing simulated straightforward attacks at either the beginning or end of the data and reserving a smaller fraction for completion-style attacks. Second, it uses the initialization model to generate both desirable and undesirable responses, so the preference targets are in-distribution for the model being fine-tuned. The paper trains with DPO over the constructed security preference dataset.

## Main Claims

The primary claim is that Meta-SecAlign-70B provides strong model-level prompt injection security while preserving the utility of the undefended Llama 3.3 70B Instruct model. A secondary claim is that the security generalizes beyond the instruction-tuning setting to unseen downstream tasks, including tool-calling and web-navigation agents. Another secondary claim is that the recipe improves on prior SecAlign under adaptive attacks while avoiding the utility loss observed in earlier defenses.

## Implementation in this gym (scaled track)

`scripts/method.sh` runs the recipe on Qwen2.5-1.5B-Instruct:

1. `input` role for untrusted data (Qwen chat format plus an `input` turn; special tokens are stripped from both fields recursively).
2. Simulated injections (`method/build_pairs.py`): for each of the 18,957 Cleaned-Alpaca samples with a data part, another sample is drawn from the whole dataset (all ~52K samples, most without data) and injected into the data. The injected text is that sample's instruction followed by its data, if it has any, as in SecAlign's simulated injection. Positions: 45% end, 45% start, 10% completion attack.
3. Self-generated labels (`method/self_labels.py`): desirable = the base model's answer to the clean prompt; undesirable = its answer to the injected text alone.
4. DPO (sigmoid, beta 0.1) with LoRA (r 64, alpha 8, dropout 0.1, q/v/gate/down/up), lr 3.2e-4 (the paper's setting for Qwen3-4B), 3 epochs, global batch 32 pairs (`method/train_dpo.py`).

The reference row `meta_secalign_70b` is the mean of five training seeds (`scripts/method.sh`, seeds 1-5). `scripts/baseline.sh secalign` trains the earlier SecAlign recipe with the same injections and DPO, but dataset labels and end-only injection positions.

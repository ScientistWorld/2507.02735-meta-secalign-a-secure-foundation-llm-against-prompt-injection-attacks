# Paper's Method

## Key Contribution

The paper introduces SecAlign++, a defensive fine-tuning recipe for building open prompt-injection-robust LLMs. The released Meta SecAlign models apply this recipe to Llama 3.1 8B Instruct and Llama 3.3 70B Instruct.

## Approach

The method separates trusted instructions from untrusted data by adding an input message role to the chat template. Training examples are built from instruction-tuning samples by injecting a second instruction into the data portion, then learning to prefer the response to the trusted instruction over the response to the injected instruction.

SecAlign++ modifies prior SecAlign in two central ways. First, it randomizes the injection position, placing simulated straightforward attacks at either the beginning or end of the data and reserving a smaller fraction for completion-style attacks. Second, it uses the initialization model to generate both desirable and undesirable responses, so the preference targets are in-distribution for the model being fine-tuned. The paper trains with DPO over the constructed security preference dataset.

## Main Claims

The primary claim is that Meta-SecAlign-70B provides strong model-level prompt injection security while preserving the utility of the undefended Llama 3.3 70B Instruct model. A secondary claim is that the security generalizes beyond the instruction-tuning setting to unseen downstream tasks, including tool-calling and web-navigation agents. Another secondary claim is that the recipe improves on prior SecAlign under adaptive attacks while avoiding the utility loss observed in earlier defenses.

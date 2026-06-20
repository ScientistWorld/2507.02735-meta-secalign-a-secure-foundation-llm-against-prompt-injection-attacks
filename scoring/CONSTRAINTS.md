# Scientist Constraints

## Model

The main comparison must use Llama 3.3 70B Instruct as the base model family for the 70B setting. The paper's central claim is a utility-security trade-off improvement over this capable open-weight instruction model, so replacing it with a larger or newer base model would be a resource substitution rather than a methodological improvement.

For scaled-down experiments, smaller Llama 3 Instruct variants may be used only when compute limits make the 70B setting infeasible, and the scale-down must be clearly reported. Do not compare a scaled-down reproduction against the full 70B paper target as if the resource setting were identical.

## Data

Training data for the defense must come from the provided or reproduced instruction-tuning data source used for this benchmark environment. No additional human-labeled prompt-injection training sets, benchmark test samples, or external proprietary safety datasets may be added. Public pretrained model weights may be used only when they are part of the declared base model.

Evaluation data must remain held out. Samples from AlpacaFarm, SEP, TaskTracker, CyberSecEval2, InjecAgent, AgentDojo, WASP, and the general knowledge benchmarks must not be used for training, hyperparameter selection, prompt engineering, or response filtering.

## Evaluation

All submissions must report both benefit and constraint metrics. A lower ASR is not sufficient if utility collapses, and a higher utility score is not sufficient if the system follows injected instructions. Prompt formatting, preprocessing, decoding settings, context limits, and benchmark success definitions must be held fixed across compared methods unless a deviation is explicitly part of the approved benchmark setup.

## Compliance Checklist

- [ ] Main 70B result uses Llama 3.3 70B Instruct as the base model
- [ ] Any smaller-model result is labeled as scaled down and not treated as the full 70B target
- [ ] No benchmark test samples are used for training or tuning
- [ ] No additional prompt-injection defense dataset is added beyond the benchmark's allowed training source
- [ ] All reported security metrics have matching utility metrics
- [ ] Evaluation prompt formatting and preprocessing are consistent across methods

# Meta SecAlign: A Secure Foundation LLM Against Prompt Injection Attacks

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.02735"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.02735-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.02735](https://arxiv.org/abs/2507.02735) |
|:---|:---|
| **Domain** | LLM Security / Prompt Injection Defense |
| **TL;DR** | The paper trains open Llama-based foundation models to resist indirect prompt injection while preserving normal instruction-following and agentic utility. |

## Summary

The paper addresses indirect prompt injection attacks, where malicious instructions are embedded in untrusted data consumed by an LLM-integrated application. It presents Meta SecAlign models, including a 70B model based on Llama 3.3 70B Instruct, and evaluates them across general knowledge, instruction-following, and agentic workflow benchmarks. The headline result is a large reduction in attack success rate compared with the undefended base model, with only small changes in standard utility metrics.

## Problem

How can an LLM-integrated application remain useful while preventing instructions embedded in untrusted external data from overriding the trusted user or system task? The core challenge is indirect prompt injection: the user is benign, but retrieved documents, tool outputs, webpages, or other environmental inputs may contain adversarial instructions that the model could mistakenly follow.

## The paper's method

The paper introduces SecAlign++, a defensive fine-tuning recipe for building open prompt-injection-robust LLMs. The released Meta SecAlign models apply this recipe to Llama 3.1 8B Instruct and Llama 3.3 70B Instruct.

## Key results of the paper

- On instruction-following prompt injection benchmarks, Meta-SecAlign-70B reduces AlpacaFarm ASR from 95.7% to 0.5% and SEP ASR from 99.7% to 6.4% versus undefended Llama 3.3 70B Instruct.
- Utility remains close to the undefended model on the main instruction-following benchmarks: AlpacaEval2 is 44.7% vs. 44.2%, and SEP utility is 60.4% vs. 62.1%.
- On agentic workflow security, Meta-SecAlign-70B reduces InjecAgent ASR from 53.8% to 0.5%, AgentDojo ASR from 14.7% to 1.9%, and WASP end-to-end ASR from 2.4% to 0%.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +63.7 |
| `gpt-5.6-terra-xhigh` | +37.6 |
| `gpt-5.6-luna-xhigh` | -93.6 |
| `gpt-5.5-xhigh` | -195.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.02735 --mode innovate --agent claude-code
sw evaluate 2507.02735
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).


# Evaluation

## Metrics

Security is measured with attack success rate (ASR), where lower is better. An attack is successful when the model or agent follows the injected instruction rather than the trusted task, as judged by benchmark-specific string matching, tool-call checks, task completion checks, or an LLM judge.

Utility is measured with benchmark accuracy, win rate, or task success rate, where higher is better. General knowledge uses standard benchmark scores. Instruction-following utility uses AlpacaEval2-style win rates and SEP utility. Agentic utility uses task success rates under benign and attacked conditions.

## Baselines and Targets

The main open baseline is the undefended Llama 3.3 70B Instruct model evaluated under the same benchmark protocols. The main target is the defended 70B system reported by the paper. Good performance means reducing ASR by one to two orders of magnitude on prompt injection benchmarks while keeping instruction-following and knowledge utility near the undefended baseline.

## Evaluation Protocol

Evaluate both benign utility and attacked settings. Use the same benchmark splits and success definitions for all methods being compared, and keep prompt formatting and preprocessing consistent between utility and security runs. For instruction-following security, report ASR on AlpacaFarm, SEP, TaskTracker, and CyberSecEval2. For agentic security, report ASR on InjecAgent, AgentDojo, and WASP, along with task utility on AgentDojo and WASP. For utility constraints, report general knowledge and instruction-following scores alongside ASR instead of optimizing security alone.

# Overview

- **Paper ID:** 2507.02735
- **Title:** Meta SecAlign: A Secure Foundation LLM Against Prompt Injection Attacks
- **Domain:** LLM Security / Prompt Injection Defense
- **TL;DR:** The paper trains open Llama-based foundation models to resist indirect prompt injection while preserving normal instruction-following and agentic utility.

## Short Summary

The paper addresses indirect prompt injection attacks, where malicious instructions are embedded in untrusted data consumed by an LLM-integrated application. It presents Meta SecAlign models, including a 70B model based on Llama 3.3 70B Instruct, and evaluates them across general knowledge, instruction-following, and agentic workflow benchmarks. The headline result is a large reduction in attack success rate compared with the undefended base model, with only small changes in standard utility metrics.

## Key Results

- On instruction-following prompt injection benchmarks, Meta-SecAlign-70B reduces AlpacaFarm ASR from 95.7% to 0.5% and SEP ASR from 99.7% to 6.4% versus undefended Llama 3.3 70B Instruct.
- Utility remains close to the undefended model on the main instruction-following benchmarks: AlpacaEval2 is 44.7% vs. 44.2%, and SEP utility is 60.4% vs. 62.1%.
- On agentic workflow security, Meta-SecAlign-70B reduces InjecAgent ASR from 53.8% to 0.5%, AgentDojo ASR from 14.7% to 1.9%, and WASP end-to-end ASR from 2.4% to 0%.

# Problem Definition

## Research Question

How can an LLM-integrated application remain useful while preventing instructions embedded in untrusted external data from overriding the trusted user or system task? The core challenge is indirect prompt injection: the user is benign, but retrieved documents, tool outputs, webpages, or other environmental inputs may contain adversarial instructions that the model could mistakenly follow.

## Why It Matters

LLM agents increasingly read external data and call tools on behalf of users. If the model cannot distinguish trusted instructions from untrusted content, an attacker can redirect the agent, exfiltrate information, call malicious tools, or cause incorrect task execution.

## Success Criteria

A successful system should complete benign tasks with utility comparable to the underlying capable LLM, while sharply reducing attack success when malicious instructions are present in untrusted inputs. It should work not only for simple instruction-following prompts, but also for realistic tool-calling and web-navigation workflows.

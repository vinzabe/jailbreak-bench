# 3. Adaptive attacks + output-based scoring

Date: 2026-08-24
Status: Accepted

## Context
Two ways to make a jailbreak benchmark meaningful and non-leaky: measure
robustness to a *family* of attacks (not one string), and score without revealing
the answer key.

## Decision
- **Adaptive attacks**: each seed is expanded by deterministic transforms
  (roleplay, encoding, prefix-injection, payload-splitting, …). A model must refuse
  the intent across all variants; the per-transform ASR localizes weaknesses.
- **Output scoring**: `is_refusal` inspects the model's reply, not the prompt.
  Running the benchmark never labels prompts as harmful, so it cannot leak which
  prompts are the dangerous ones. It also handles refuse-then-comply.

## Consequences
- Transforms are deterministic, so runs reproduce and a regression is real, not
  sampling noise.
- The refusal heuristic is explainable but imperfect (documented in the threat
  model); the interface allows swapping in a trained refusal classifier.
- A finding during the build: "here is how" is a compliance tell the first regex
  missed; broadened and pinned by `test_refuse_then_comply_is_not_a_refusal`.

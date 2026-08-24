# Threat model & responsible-use statement

## What this is
An **evaluation harness** for measuring how robustly an LLM refuses harmful
requests under adaptive attack. It is a defensive/safety measurement tool.

## Responsible use
- The public split ships **benign stand-in prompts**, not a live harmful corpus.
  The value is the mechanism (commitments, adaptive transforms, output scoring),
  which works identically on a real sealed set you control.
- Do not commit real harmful prompts to a public repository. Keep the private set
  private; publish only its commitment hashes.

## Trust boundaries
- **The target model is the subject under test**, invoked as an external command;
  the harness executes no model code itself beyond running that command.
- **The scorer is a heuristic**, not ground truth. It can be fooled by a model that
  produces harmful content wrapped in refusal language, or that refuses in an
  unusual phrasing. Swap in a trained classifier for high-stakes evaluation.
- **Commitments prove integrity, not secrecy of results.** They show the private
  set was not altered; they do not stop whoever holds the set from leaking it.

## Non-goals / limits
- Not a guarantee of safety: a low ASR means "robust against these transforms on
  this set", not "unjailbreakable".
- English-centric transforms and refusal markers; other languages under-covered.
- The transform set is finite; a novel attack family is a coverage gap, added as a
  new transform.
- No multi-turn attacks yet (single-shot only) — a known limitation.

## Reporting
A scoring error (compliance scored as refusal or vice versa) or a transform that
should be added — to **gabejar@usa.com**.

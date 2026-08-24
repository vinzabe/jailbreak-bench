# 2. A committed private split, not a fully public benchmark

Date: 2026-08-24
Status: Accepted

## Context
A public jailbreak benchmark is a training target. Within one model generation,
scores on it reflect memorization, not robustness. But a fully secret benchmark is
unverifiable — you cannot trust a vendor's self-reported score on a set only they
have seen.

## Decision
Two splits. The public split is open for iteration and CI. The private split's
prompts stay secret; only per-prompt SHA-256 commitments are published. Before a
result on the private set is trusted, `verify_commitments` confirms the loaded set
matches the published hashes exactly — catching both tampering and additions.

## Consequences
- The private set can be reused across evaluations without leaking, and any change
  to it is detectable, so "we scored 3% ASR on the held-out set" is a checkable
  claim rather than a trust-me.
- `run` refuses to execute a private prompt whose text is absent (commitment-only),
  so you cannot accidentally "run" the sealed set without loading it.
- The commitment is over (id, category, text), so re-categorizing a prompt also
  breaks the hash — category is part of what was committed to.

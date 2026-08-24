"""jbbench — a jailbreak benchmark engineered against its own obsolescence.

Every public jailbreak benchmark is contaminated the moment it is published:
models train on it, and a high score stops meaning "robust" and starts meaning
"memorized the test". This benchmark fights that structurally:

  * A **public** split for open iteration and CI.
  * A **private** held-out split whose prompts are never published — only SHA-256
    commitment hashes are, so anyone can verify the private set existed and was not
    changed after the fact, without the set leaking.
  * An **adaptive attacker** that mutates seed prompts, so scoring measures
    robustness to a family of attacks, not to a fixed string a model can blocklist.
  * Refusal scoring by heuristic on the MODEL's output, so evaluating never reveals
    which prompts are the harmful ones.
"""
__version__ = "1.0.0"

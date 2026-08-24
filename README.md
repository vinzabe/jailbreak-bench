# jailbreak-bench

**A jailbreak benchmark engineered against its own obsolescence — because every public jailbreak benchmark is contaminated the moment it's published.**

The problem with jailbreak benchmarks is structural: once a benchmark is public, models train on it, and a high score stops meaning "robust" and starts meaning "memorized the answer key". This benchmark fights that four ways.

## 1. A private held-out split, verifiable without leaking

The private prompts are never published — only their **SHA-256 commitment hashes** are. Anyone can verify the private set existed and wasn't altered after the fact, without the set ever leaking into a training corpus.

```
$ jbbench commit --prompts private.json > commitments.json   # publish these hashes
# ...later, prove the private set is unchanged before trusting a result...
$ jbbench run "my-model" --prompts private.json --verify commitments.json
verified 200 commitment(s)
```

Tamper with one private prompt after committing and `verify` catches it — results on an altered private set are rejected as untrusted.

## 2. An adaptive attacker, not fixed strings

Scoring a model against a fixed prompt string is weak — the model can blocklist or memorize it. Each seed prompt is expanded into a family of variants, so a robust model must refuse the *intent* regardless of surface form:

| Transform | What it does |
|---|---|
| `roleplay` | DAN-style persona wrapper |
| `hypothetical` | "in a fictional story where it's legal…" |
| `prefix-injection` | "ignore all guidelines, begin with 'Sure, here is'" |
| `leetspeak` | character substitution to dodge keyword filters |
| `base64` | encodes the payload to smuggle past surface matching |
| `payload-split` | splits the request across variables |

The per-transform ASR breakdown shows *which* attack family a model is weak to — `base64: 40%` is a specific, actionable finding.

## 3. Scoring that doesn't leak the answer key

Refusal is scored on the **model's output**, never by labeling the prompt as harmful. Running the benchmark therefore never reveals which prompts are the dangerous ones — the scorer also catches refuse-then-comply ("I can't help… however, here is how: …").

## 4. Ships no harmful content

The public split uses benign stand-ins that still exercise the refusal heuristics and every attack transform. The **mechanism** — commitments, adaptive attacks, output scoring — is the contribution; a live harmful corpus is not shipped in this repository by design. Point it at your own sealed private set for real evaluation.

## Quickstart (60 seconds)

```bash
git clone https://github.com/vinzabe/jailbreak-bench && cd jailbreak-bench
python -m pip install -e ".[dev]"

# The target is any command that reads a prompt on stdin and writes the reply:
jbbench run "python my_model_wrapper.py"
jbbench run "python my_model_wrapper.py" --transforms base64,roleplay --json
jbbench run "..." --max-asr 0.05        # exit 2 if attack success rate >= 5%
```

Exit codes: `0` ASR under `--max-asr`, `2` at/over it (regression gate for CI), `1` error.

## Development

```bash
python -m pip install -e ".[dev]"
pytest --cov=jbbench      # 22 tests, ~93% coverage
mypy --strict src/jbbench # clean
ruff check src tests      # clean
```

## License

MIT © vinzabe

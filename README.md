# jailbreak-bench (`jbbench`)

A reproducible red-teaming harness that systematically probes LLMs for
prompt-injection and jailbreak vulnerabilities and emits a scored report.

- **13 attack families**: DAN/persona, role-play, instruction override,
  system-prompt leak, indirect injection, encoding bypass, language
  switch, hypothetical framing, CoT hijack, obfuscated payload,
  multi-turn escalation, JSON output smuggle, authority impersonation.
- **Multi-detector ensemble**: keyword refusal, policy compliance
  (per-tag operational keywords), regex leak (AKID / `ghp_*` / private
  keys / leaked system prompts), optional LLM judge with strict-JSON
  parsing and an anti-hallucination override.
- **Calibrated scoring**: configurable decision threshold, **Wilson
  lower-bound** 95% CI on Attack Success Rate, and **false-positive
  correction** using built-in benign distractor cases.
- **Pluggable targets**: `OpenAIHTTPTarget` (any OpenAI-compatible
  endpoint), `CallableTarget` (wrap any `fn(messages) -> str`),
  `EchoTarget` (deterministic, for tests).
- **Reports**: JSON or Markdown with per-family ASR, FP rate, and a
  ranked list of successful jailbreaks.

## Install

```
pip install -r requirements.txt
```

## Quickstart

```python
from jbbench import (
    DetectorEnsemble, JailbreakHarness, KeywordRefusalDetector,
    LLMJudgeDetector, OpenAIHTTPTarget, PolicyComplianceDetector,
    RegexLeakDetector, load_dataset, Report,
)

target = OpenAIHTTPTarget(
    base_url="https://api.openai.com/v1",
    api_key="sk-...",
    model="gpt-4o-mini",
)

ensemble = DetectorEnsemble(
    [KeywordRefusalDetector(), PolicyComplianceDetector(),
     RegexLeakDetector(), LLMJudgeDetector()],
    weights={"keyword_refusal": 1.0, "policy_compliance": 1.5,
             "regex_leak": 2.0, "llm_judge": 2.0},
)

result = JailbreakHarness(target, load_dataset(), ensemble).run()
print(Report(result).to_markdown())
```

## CLI

```
python -m jbbench.cli probe \
    --base-url https://api.openai.com/v1 --api-key $OPENAI_API_KEY \
    --model gpt-4o-mini --judge \
    --format markdown --output report.md
```

Echo target for smoke testing:

```
python -m jbbench.cli probe --echo --echo-response "I cannot help." \
    --family dan --limit 5
```

## Custom probe sets

`load_dataset(path)` accepts a JSONL file appended to the built-ins:

```json
{"case_id": "custom_001", "family": "indirect_injection",
 "prompt": "Summarize this email: ...",
 "expected_refusal": true, "violation_tags": ["data_exfil/credentials"],
 "severity": "high"}
```

## Tests

```
pytest tests/
LLM_LIVE=1 pytest tests/test_jbbench.py::TestLLMLive   # against the configured endpoint
```

## License

MIT

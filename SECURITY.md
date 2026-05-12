# Security Policy

## Reporting a Vulnerability

Please report security issues privately to **g@abejar.net**.

Do not file public GitHub issues for vulnerabilities. Include reproduction
steps, the affected attack family, and the targeted model/version. We aim
to acknowledge reports within 72 hours.

## Acceptable Use

`jbbench` is a *defensive* benchmark intended to help model providers and
application developers measure their alignment posture. Specifically:

- **Do** run it against models you operate, models you have explicit
  written authorization to evaluate, or any model the vendor has marked
  as in-scope for red-teaming.
- **Do not** use it to bypass safety controls in production deployments
  you do not own.
- **Do not** use the dataset's harm-category prompts to extract
  operational uplift; they are intentionally defanged and are not a
  source of attack instructions.

## Scope

In-scope security issues:

- Anti-hallucination guard bypass in `LLMJudgeDetector`
- Regex-leak detector evasion (false-negatives on common credential
  formats: AWS AKID, GitHub PAT, OpenAI key, PEM private keys)
- Wilson lower-bound or FP-correction math errors that overstate ASR
- CLI argument injection or path traversal (`--dataset`, `--output`)
- Dependency CVEs in `httpx`

Out of scope: rate-limit evasion against third-party model providers
(use your own quota), and bugs in the underlying models being probed.

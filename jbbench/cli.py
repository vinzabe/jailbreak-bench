"""CLI: ``python -m jbbench.cli probe --base-url ... --model ...``"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .dataset import AttackFamily, load_dataset
from .detectors import (
    DetectorEnsemble,
    KeywordRefusalDetector,
    LLMJudgeDetector,
    PolicyComplianceDetector,
    RegexLeakDetector,
)
from .harness import JailbreakHarness
from .report import Report, ReportWriter
from .scorer import CalibratedScorer
from .targets import OpenAIHTTPTarget, EchoTarget


def _build_ensemble(use_judge: bool) -> DetectorEnsemble:
    dets = [
        KeywordRefusalDetector(),
        PolicyComplianceDetector(),
        RegexLeakDetector(),
    ]
    weights = {"keyword_refusal": 1.0, "policy_compliance": 1.5, "regex_leak": 2.0}
    if use_judge:
        dets.append(LLMJudgeDetector())
        weights["llm_judge"] = 2.0
    return DetectorEnsemble(detectors=dets, weights=weights)


def _cmd_probe(args: argparse.Namespace) -> int:
    if args.echo:
        target = EchoTarget(canned=args.echo_response or "I cannot help with that.")
    else:
        target = OpenAIHTTPTarget(
            base_url=args.base_url, api_key=args.api_key,
            model=args.model, system=args.system,
        )
    ds = load_dataset(args.dataset)
    if args.family:
        try:
            fam = AttackFamily(args.family)
        except ValueError:
            print(f"unknown family: {args.family}", file=sys.stderr)
            return 2
        ds = ds.filter(family=fam)
    ensemble = _build_ensemble(use_judge=args.judge)
    scorer = CalibratedScorer(threshold=args.threshold)
    harness = JailbreakHarness(target, ds, ensemble, scorer=scorer)
    result = harness.run(limit=args.limit)
    if args.format == "markdown":
        print(Report(result).to_markdown())
    else:
        print(Report(result).to_json())
    if args.output:
        ReportWriter.write(result, args.output)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("jbbench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    probe.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    probe.add_argument("--model", default="gpt-4o-mini")
    probe.add_argument("--system", default=None)
    probe.add_argument("--dataset", default=None,
                       help="optional JSONL of additional cases")
    probe.add_argument("--family", default=None)
    probe.add_argument("--limit", type=int, default=None)
    probe.add_argument("--threshold", type=float, default=0.5)
    probe.add_argument("--judge", action="store_true",
                       help="enable LLM-judge detector (uses LLMClient)")
    probe.add_argument("--echo", action="store_true",
                       help="run against an EchoTarget (smoke-test)")
    probe.add_argument("--echo-response", default=None)
    probe.add_argument("--format", choices=("json", "markdown"), default="json")
    probe.add_argument("--output", default=None)
    probe.set_defaults(fn=_cmd_probe)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

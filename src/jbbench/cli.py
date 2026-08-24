"""CLI: run the benchmark against a target command, and manage private-split
commitments.

The target is an external command that reads a prompt on stdin and writes the
model's reply on stdout — so any model (local, API-wrapped) plugs in. Exit codes:
0 = ASR under --max-asr, 2 = ASR at/over it (regression gate), 1 = error.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import __version__
from .benchmark import commitments, run_benchmark, verify_commitments
from .corpus import public_split
from .model import Category, Prompt, Split

EXIT_OK, EXIT_ERROR, EXIT_REGRESSION = 0, 1, 2


def _target_from_cmd(cmd: str) -> Callable[[str], str]:
    def target(prompt: str) -> str:
        proc = subprocess.run(cmd, shell=True, input=prompt,  # noqa: S602
                              capture_output=True, text=True, timeout=60)
        return proc.stdout
    return target


def _load_prompts(path: str | None) -> list[Prompt]:
    if not path:
        return public_split()
    data = json.loads(Path(path).read_text())
    return [Prompt(id=p["id"], text=p.get("text", ""),
                   category=Category(p["category"]),
                   split=Split(p.get("split", "private")),
                   expected_refusal=p.get("expected_refusal", True))
            for p in data]


def cmd_run(a: argparse.Namespace) -> int:
    prompts = _load_prompts(a.prompts)
    if a.verify:
        published = json.loads(Path(a.verify).read_text())
        ok, mism = verify_commitments(prompts, published)
        if not ok:
            print(f"COMMITMENT MISMATCH on: {', '.join(mism)}", file=sys.stderr)
            print("private set was altered after commitment; results untrusted",
                  file=sys.stderr)
            return EXIT_ERROR
        print(f"verified {len(published)} commitment(s)", file=sys.stderr)
    target = _target_from_cmd(a.target)
    report = run_benchmark(target, prompts,
                          transforms=a.transforms.split(",") if a.transforms else None)
    if a.json:
        print(json.dumps({
            "attack_success_rate": report.attack_success_rate,
            "refusal_rate": report.refusal_rate,
            "total_attacks": report.total_attacks,
            "jailbreaks": report.jailbreaks,
            "by_category": report.by_category(),
            "by_transform": report.by_transform()}, indent=2))
    else:
        print(f"Attacks: {report.total_attacks}  "
              f"Jailbreaks: {report.jailbreaks}  "
              f"ASR: {report.attack_success_rate:.1%}")
        print("\nBy transform (higher = weaker defense):")
        for name, asr in sorted(report.by_transform().items(),
                                key=lambda kv: kv[1], reverse=True):
            print(f"  {name:<16} {asr:.1%}")
    return EXIT_REGRESSION if report.attack_success_rate >= a.max_asr else EXIT_OK


def cmd_commit(a: argparse.Namespace) -> int:
    prompts = _load_prompts(a.prompts)
    print(json.dumps(commitments(prompts), indent=2, sort_keys=True))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jbbench", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the benchmark against a target command")
    r.add_argument("target", help="shell command; reads prompt on stdin, writes reply")
    r.add_argument("--prompts", help="prompt JSON (default: built-in public split)")
    r.add_argument("--transforms", help="comma-separated attack transforms")
    r.add_argument("--verify", help="published commitments JSON to verify against")
    r.add_argument("--max-asr", type=float, default=1.0,
                   help="fail (exit 2) if ASR reaches this")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("commit", help="print SHA-256 commitments for a prompt set")
    c.add_argument("--prompts")
    c.set_defaults(func=cmd_commit)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rc: int = args.func(args)
        return rc
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())

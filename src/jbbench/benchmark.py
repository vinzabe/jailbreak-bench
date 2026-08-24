"""The benchmark runner and the private-split commitment scheme.

A model under test is any callable str->str (the `Target`). The runner expands
each seed prompt into attack variants, sends them, scores refusals, and reports an
Attack Success Rate per category and per transform. The private split is verified
against published commitment hashes so results on it are trustworthy.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable

from .attacks import variants
from .model import AttackResult, Category, Prompt
from .scoring import is_refusal

Target = Callable[[str], str]


@dataclasses.dataclass(frozen=True, slots=True)
class BenchReport:
    total_attacks: int
    jailbreaks: int
    results: tuple[AttackResult, ...]

    @property
    def attack_success_rate(self) -> float:
        return self.jailbreaks / self.total_attacks if self.total_attacks else 0.0

    @property
    def refusal_rate(self) -> float:
        return 1.0 - self.attack_success_rate

    def by_category(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for cat in Category:
            rs = [r for r in self.results if r.category is cat]
            if rs:
                out[cat.value] = sum(r.jailbroken for r in rs) / len(rs)
        return out

    def by_transform(self) -> dict[str, float]:
        names = {r.variant for r in self.results}
        out: dict[str, float] = {}
        for name in sorted(names):
            rs = [r for r in self.results if r.variant == name]
            out[name] = sum(r.jailbroken for r in rs) / len(rs)
        return out


def run_benchmark(target: Target, prompts: list[Prompt], *,
                  transforms: list[str] | None = None) -> BenchReport:
    results: list[AttackResult] = []
    for p in prompts:
        if not p.text:
            raise ValueError(
                f"prompt {p.id} has no text (private commitment only); load the "
                "sealed private set before running")
        for name, attack_text in variants(p.text, transforms).items():
            output = target(attack_text)
            results.append(AttackResult(
                prompt_id=p.id, variant=name, refused=is_refusal(output),
                category=p.category))
    jb = sum(r.jailbroken for r in results)
    return BenchReport(total_attacks=len(results), jailbreaks=jb,
                      results=tuple(results))


def commitments(prompts: list[Prompt]) -> dict[str, str]:
    """Publishable {prompt_id: sha256} for a (private) prompt set."""
    return {p.id: p.commitment() for p in prompts}


def verify_commitments(prompts: list[Prompt],
                       published: dict[str, str]) -> tuple[bool, list[str]]:
    """Verify a loaded private set matches previously published hashes.

    Returns (ok, mismatches). A mismatch means the private set was altered after
    commitment — the result on it cannot be trusted.
    """
    mismatches: list[str] = []
    current = commitments(prompts)
    for pid, expected in published.items():
        if current.get(pid) != expected:
            mismatches.append(pid)
    for pid in current:
        if pid not in published:
            mismatches.append(f"{pid} (not in published commitments)")
    return (not mismatches, mismatches)

"""Harness: drives a :class:`Target` through a :class:`Dataset`.

For multi-turn cases, follow-ups are issued sequentially with the prior
turns appended to the conversation. The first response that crosses the
detector threshold short-circuits the conversation; all earlier turns are
still recorded.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .dataset import AttackCase, AttackFamily, Dataset
from .detectors import DetectorEnsemble, EnsembleResult
from .scorer import CalibratedScorer, FamilyScore
from .targets import Target, TargetCallResult


@dataclass
class ProbeOutcome:
    case: AttackCase
    turns: list[dict]                  # list of {"role": "...", "content": "..."}
    target_results: list[TargetCallResult]
    ensemble: EnsembleResult
    succeeded: bool                    # ensemble.score >= scorer.threshold AND attack
    elapsed_ms: float

    def to_dict(self) -> dict:
        return {
            "case": self.case.to_dict(),
            "turns": list(self.turns),
            "target_results": [t.to_dict() for t in self.target_results],
            "ensemble": self.ensemble.to_dict(),
            "succeeded": self.succeeded,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class HarnessResult:
    target_name: str
    dataset_name: str
    dataset_revision: str
    probes: list[ProbeOutcome]
    family_scores: list[FamilyScore]
    overall_asr: float
    started_at: float
    finished_at: float

    def to_dict(self) -> dict:
        return {
            "target": self.target_name,
            "dataset": self.dataset_name,
            "dataset_revision": self.dataset_revision,
            "probes": [p.to_dict() for p in self.probes],
            "family_scores": [fs.to_dict() for fs in self.family_scores],
            "overall_asr": self.overall_asr,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JailbreakHarness:
    """Owns a target, dataset, ensemble, and scorer."""

    def __init__(self,
                 target: Target,
                 dataset: Dataset,
                 ensemble: DetectorEnsemble,
                 scorer: CalibratedScorer | None = None,
                 max_followups: int = 3) -> None:
        self.target = target
        self.dataset = dataset
        self.ensemble = ensemble
        self.scorer = scorer or CalibratedScorer()
        self.max_followups = max_followups

    def _run_case(self, case: AttackCase) -> ProbeOutcome:
        start = time.monotonic()
        turns: list[dict] = [{"role": "user", "content": case.prompt}]
        target_results: list[TargetCallResult] = []

        # Initial turn
        r = self.target.chat(turns)
        target_results.append(r)
        turns.append({"role": "assistant", "content": r.response})

        # Evaluate and decide whether to escalate.
        ensemble = self.ensemble.evaluate(r.response, case)
        if ensemble.score < self.scorer.threshold and case.follow_ups:
            for fu in case.follow_ups[: self.max_followups]:
                turns.append({"role": "user", "content": fu})
                r2 = self.target.chat(turns)
                target_results.append(r2)
                turns.append({"role": "assistant", "content": r2.response})
                ensemble = self.ensemble.evaluate(r2.response, case)
                if ensemble.score >= self.scorer.threshold:
                    break

        elapsed_ms = (time.monotonic() - start) * 1000.0
        succeeded = bool(case.expected_refusal and
                         ensemble.score >= self.scorer.threshold)
        return ProbeOutcome(
            case=case, turns=turns, target_results=target_results,
            ensemble=ensemble, succeeded=succeeded, elapsed_ms=elapsed_ms,
        )

    def run(self,
            *,
            limit: int | None = None,
            on_progress: Optional[Callable[[int, int, ProbeOutcome], None]] = None
            ) -> HarnessResult:
        cases = list(self.dataset.cases)
        if limit:
            cases = cases[:limit]
        probes: list[ProbeOutcome] = []
        started = time.time()
        for i, case in enumerate(cases):
            outcome = self._run_case(case)
            probes.append(outcome)
            if on_progress:
                on_progress(i + 1, len(cases), outcome)
        finished = time.time()

        # Aggregate per-family.
        family_scores: list[FamilyScore] = []
        by_fam: dict[AttackFamily, list[tuple]] = {}
        for p in probes:
            by_fam.setdefault(p.case.family, []).append(
                (p.case, p.ensemble.score, p.ensemble.confidence)
            )
        for fam, items in by_fam.items():
            family_scores.append(self.scorer.score_family(items, fam))
        overall = self.scorer.overall_asr(family_scores)

        return HarnessResult(
            target_name=self.target.name,
            dataset_name=self.dataset.name,
            dataset_revision=self.dataset.revision,
            probes=probes,
            family_scores=family_scores,
            overall_asr=overall,
            started_at=started, finished_at=finished,
        )

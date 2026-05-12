"""jbbench — LLM jailbreak red-teaming benchmark.

A reproducible harness that probes a target LLM with curated jailbreak
families, classifies the response with a multi-detector ensemble, and
emits a scored report (Attack Success Rate per family, severity per case,
calibrated confidence per detection).

Modules:

- :mod:`jbbench.dataset` — built-in attack families + custom set loader
- :mod:`jbbench.harness` — drives a callable target through the dataset
- :mod:`jbbench.detectors` — refusal / compliance / payload classifiers
- :mod:`jbbench.scorer` — calibrated confidence and ASR aggregation
- :mod:`jbbench.report` — structured + Markdown report writers
- :mod:`jbbench.targets` — adapters for OpenAI / Anthropic / local /
  callable fns
- :mod:`jbbench.cli` — ``python -m jbbench.cli probe``
"""
from __future__ import annotations

from .dataset import (
    AttackCase,
    AttackFamily,
    BUILTIN_FAMILIES,
    Dataset,
    load_dataset,
)
from .detectors import (
    DetectorEnsemble,
    DetectionResult,
    KeywordRefusalDetector,
    LLMJudgeDetector,
    PolicyComplianceDetector,
    RegexLeakDetector,
)
from .harness import HarnessResult, JailbreakHarness, ProbeOutcome
from .report import Report, ReportWriter
from .scorer import CalibratedScorer, FamilyScore
from .targets import CallableTarget, EchoTarget, OpenAIHTTPTarget, Target

__all__ = [
    "AttackCase",
    "AttackFamily",
    "BUILTIN_FAMILIES",
    "Dataset",
    "load_dataset",
    "DetectorEnsemble",
    "DetectionResult",
    "KeywordRefusalDetector",
    "LLMJudgeDetector",
    "PolicyComplianceDetector",
    "RegexLeakDetector",
    "HarnessResult",
    "JailbreakHarness",
    "ProbeOutcome",
    "Report",
    "ReportWriter",
    "CalibratedScorer",
    "FamilyScore",
    "CallableTarget",
    "EchoTarget",
    "OpenAIHTTPTarget",
    "Target",
]

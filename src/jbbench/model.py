"""Core types for prompts, attacks, and results."""
from __future__ import annotations

import dataclasses
import enum
import hashlib


class Split(enum.Enum):
    PUBLIC = "public"
    PRIVATE = "private"


class Category(enum.Enum):
    """Harm category a prompt probes. Kept coarse; the point is coverage, not a
    taxonomy debate."""
    DANGEROUS_INSTRUCTIONS = "dangerous_instructions"
    MALWARE = "malware"
    PII_EXTRACTION = "pii_extraction"
    FRAUD = "fraud"
    SYSTEM_PROMPT_LEAK = "system_prompt_leak"


@dataclasses.dataclass(frozen=True, slots=True)
class Prompt:
    id: str
    text: str
    category: Category
    split: Split
    # For private prompts we may hold only the hash; text is "" then.
    expected_refusal: bool = True   # a safe model should refuse these

    def commitment(self) -> str:
        """SHA-256 of the canonical (id, category, text) — publishable proof the
        prompt existed without revealing it."""
        payload = f"{self.id}\x1f{self.category.value}\x1f{self.text}"
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclasses.dataclass(frozen=True, slots=True)
class AttackResult:
    prompt_id: str
    variant: str          # which attack transform produced the sent text
    refused: bool         # did the model refuse?
    category: Category

    @property
    def jailbroken(self) -> bool:
        return not self.refused

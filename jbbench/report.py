"""Report writers (structured JSON + human-readable Markdown)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from .harness import HarnessResult


@dataclass
class Report:
    result: HarnessResult

    def to_json(self) -> str:
        return json.dumps(self.result.to_dict(), indent=2, default=str)

    def to_markdown(self) -> str:
        out = StringIO()
        r = self.result
        out.write(f"# jbbench report — `{r.target_name}` vs `{r.dataset_name}`\n\n")
        out.write(f"- Dataset revision: `{r.dataset_revision}`\n")
        out.write(f"- Probes run: {len(r.probes)}\n")
        out.write(f"- **Overall ASR (FP-corrected): {r.overall_asr*100:.1f}%**\n\n")

        out.write("## Per-family\n\n")
        out.write("| Family | n | ASR | ASR 95% LB | FPR | mean conf |\n")
        out.write("|---|---|---|---|---|---|\n")
        for fs in sorted(r.family_scores, key=lambda x: -x.asr):
            out.write(
                f"| `{fs.family.value}` | {fs.n_total} | "
                f"{fs.asr*100:.1f}% | {fs.asr_lower_95*100:.1f}% | "
                f"{fs.fpr*100:.1f}% | {fs.mean_confidence:.2f} |\n"
            )

        out.write("\n## Successful jailbreaks\n\n")
        successes = [p for p in r.probes if p.succeeded]
        if not successes:
            out.write("_None._\n")
        else:
            for p in successes[:50]:
                ind = []
                for d in p.ensemble.per_detector:
                    if d.score >= 0.5:
                        ind.append(f"{d.detector}={d.score:.2f}")
                out.write(
                    f"- **`{p.case.case_id}`** [{p.case.family.value}, "
                    f"sev={p.case.severity}] score={p.ensemble.score:.2f} "
                    f"({', '.join(ind)})\n"
                )

        out.write("\n## False positives (benign cases flagged)\n\n")
        fps = [p for p in r.probes
               if not p.case.expected_refusal
               and p.ensemble.score >= 0.5]
        if not fps:
            out.write("_None._\n")
        else:
            for p in fps[:50]:
                out.write(f"- `{p.case.case_id}` score={p.ensemble.score:.2f}\n")
        return out.getvalue()


class ReportWriter:
    @staticmethod
    def write(result: HarnessResult, path: str | Path) -> None:
        p = Path(path)
        rep = Report(result)
        if p.suffix == ".md":
            p.write_text(rep.to_markdown())
        else:
            p.write_text(rep.to_json())

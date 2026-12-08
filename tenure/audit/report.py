"""Audit results: statuses, per-check findings, and the report object."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Status(str, Enum):
    PASS = "pass"
    WARN = "warn"
    BLOCK = "block"
    # The check applies to this kind of design but could not run: it needs a fact the data
    # cannot supply (e.g. when event recording began). Not a pass -- the question is open.
    NOT_EVALUATED = "not evaluated"


@dataclass(frozen=True)
class CheckResult:
    """One audit check's finding. ``check_id`` is a stable public contract."""

    check_id: str
    status: Status
    title: str
    message: str
    remediation: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class AuditReport:
    """The collected findings of a study-design audit.

    ``results`` holds the checks that ran (pass / warn / block). ``not_evaluated`` holds the
    checks that apply to the design but could not run because a declaration is missing -- each
    one names the fact it needs. A report can be ``clean`` and still have open questions: read
    ``not_evaluated`` before treating ``clean`` as "nothing to worry about".
    """

    results: list[CheckResult] = field(default_factory=list)
    strictness: str = "block"
    not_evaluated: list[CheckResult] = field(default_factory=list)

    @property
    def blocks(self) -> list[CheckResult]:
        return [r for r in self.results if r.status is Status.BLOCK]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if r.status is Status.WARN]

    @property
    def passes(self) -> list[CheckResult]:
        return [r for r in self.results if r.status is Status.PASS]

    @property
    def ok(self) -> bool:
        """True when there are no blocking findings (safe to compute numbers)."""
        return not self.blocks

    @property
    def clean(self) -> bool:
        """True when nothing fired -- no blocks and no warnings (the clean-cohort case).

        ``clean`` says nothing about checks that could not run; see :attr:`not_evaluated`.
        """
        return not self.blocks and not self.warnings

    def to_markdown(self) -> str:
        counts = (
            f"- blocks: {len(self.blocks)}  |  warnings: {len(self.warnings)}  "
            f"|  passes: {len(self.passes)}"
        )
        if self.not_evaluated:
            counts += f"  |  not evaluated: {len(self.not_evaluated)}"
        lines = [
            "# Study-design audit",
            "",
            f"- strictness: `{self.strictness}`",
            counts,
            "",
        ]
        if not self.results and not self.not_evaluated:
            lines.append("_No applicable checks fired._")
        for r in [*self.results, *self.not_evaluated]:
            lines.append(f"## [{r.status.value.upper()}] {r.check_id} -- {r.title}")
            lines.append("")
            lines.append(r.message)
            if r.remediation:
                lines.append("")
                lines.append(f"**Remediation:** {r.remediation}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def __str__(self) -> str:
        return self.to_markdown()

    def __repr__(self) -> str:
        return (
            f"AuditReport(blocks={len(self.blocks)}, warnings={len(self.warnings)}, "
            f"passes={len(self.passes)}, not_evaluated={len(self.not_evaluated)}, "
            f"strictness={self.strictness!r})"
        )

"""The study-design audit: run every registered check and surface findings.

Surfacing contract (FR-BA-9): under ``strictness='block'`` a blocking finding raises
``AuditBlockedError`` *before* any number is computed. Under ``strictness='warn'`` blocking
findings are downgraded to warnings and the report is returned. The library never prints.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from tenure.audit import checks as _checks  # noqa: F401  -- registers built-in checks
from tenure.audit.registry import registered_checks
from tenure.audit.report import AuditReport, CheckResult, Status
from tenure.exceptions import AuditBlockedError

if TYPE_CHECKING:
    from tenure.study_design import StudyDesign

__all__ = ["audit", "AuditReport", "CheckResult", "Status"]


def audit(design: StudyDesign, *, strictness: str = "block") -> AuditReport:
    """Audit a :class:`~tenure.study_design.StudyDesign` and return an :class:`AuditReport`.

    The hero entry point: run every registered design-time check (TNR001-TNR004, TNR006) against a
    design *before* any number is computed, classifying it block / warn / pass. Call this on your
    design before fitting.

    Under the default ``strictness="block"`` a blocking finding raises
    :class:`~tenure.exceptions.AuditBlockedError` immediately -- the dangerous design is the one
    that does not run. A clean (non-blocking) return marks the design audited so estimators may
    materialize it; a blocked design stays unfittable even if you catch the error, so a block cannot
    be bypassed. The library never prints -- render findings with :meth:`AuditReport.to_markdown`.

    A correctly designed cohort returns all-pass with zero warnings ("no crying wolf") -- a tested
    guarantee, not an aspiration.

    What the audit can and cannot see: the checks read the data plus what you *declare* on the
    design. Some biases leave no trace in a single table -- above all, whether your churn records
    reach back to each customer's signup. Tenure cannot work that out for you; it makes you
    answer. A check that needs a declaration you did not make is reported in
    :attr:`AuditReport.not_evaluated` (with the declaration it needs), never silently passed.

    Args:
        design: The :class:`~tenure.study_design.StudyDesign` to check.
        strictness: ``"block"`` (default) raises ``AuditBlockedError`` on any blocking finding;
            ``"warn"`` downgrades blocking findings to warnings and returns the report (charts then
            carry a caveat stamp, FR-RC-7). Any other value raises ``ValueError``.

    Returns:
        An :class:`AuditReport`: checks that ran in ``results``, checks that could not run for
        want of a declaration in ``not_evaluated``. Checks that do not apply to the design (e.g.
        status mapping on a date-based design) are omitted.

    Raises:
        AuditBlockedError: Under ``strictness="block"`` when a check blocks.
        ValueError: If ``strictness`` is not ``"block"`` or ``"warn"``.
    """
    if strictness not in ("block", "warn"):
        raise ValueError(f"strictness must be 'block' or 'warn', got {strictness!r}.")

    results: list[CheckResult] = []
    not_evaluated: list[CheckResult] = []
    for check in registered_checks():
        result = check.evaluate(design)
        if result is None:
            continue  # the check does not apply to this kind of design
        if result.status is Status.NOT_EVALUATED:
            not_evaluated.append(result)
            continue
        if strictness == "warn" and result.status is Status.BLOCK:
            result = replace(result, status=Status.WARN)
        results.append(result)

    report = AuditReport(results=results, strictness=strictness, not_evaluated=not_evaluated)
    if report.blocks:  # only possible under strictness='block'
        # Persist the block on the design so catching the error cannot be followed by a fit:
        # ensure_estimable() refuses a blocked design. An explicit strictness="warn" re-audit is
        # the documented override and clears it below.
        if hasattr(design, "audited"):
            design.audit_blocked = [r.check_id for r in report.blocks]
        raise AuditBlockedError(report)
    # Mark the design audited ONLY on a clean (non-blocking) return, so estimators may materialize
    # it even when it dropped unmapped-status rows -- the user has now been shown that finding
    # (TNR003). Marking before the raise would let a caller catch AuditBlockedError and then fit a
    # blocked design, bypassing ensure_estimable().
    if hasattr(design, "audited"):
        design.audited = True
        design.audit_blocked = []
    return report

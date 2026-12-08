"""TNR001 -- Left-truncation / delayed entry.

The question that decides it is whether event history is complete back to each customer's
origin (Full Historical Cohort, unbiased) or only from a later date (Window-Cut study, which
must be modeled with delayed entry or retention and LTV are biased upward). A single table
cannot answer that: churns that were never recorded leave no rows. So the check does not
guess from the dates. It uses ``analysis_start`` (when the data's window begins) to count the
customers the question applies to, and the user's declaration to answer it:

- delayed entry modeled -> PASS;
- ``includes_pre_entry_churners=True`` -> PASS (attested complete history);
- ``includes_pre_entry_churners=False`` without delayed entry -> BLOCK;
- customers before ``analysis_start``, completeness unstated -> WARN (asks);
- no ``analysis_start`` and nothing declared -> NOT_EVALUATED (the question is still open).
"""

from __future__ import annotations

from tenure.audit.base import AuditCheck
from tenure.audit.registry import register
from tenure.audit.report import CheckResult, Status


@register
class LeftTruncationCheck(AuditCheck):
    id = "TNR001"
    title = "Left-truncation / delayed entry"

    def evaluate(self, design) -> CheckResult | None:
        # Delayed entry modeled (entry_col or event_observed_from) -> risk sets are correct.
        if design.entry_modeled:
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                "Delayed entry is modeled; subjects join the risk set at their true tenure.",
            )

        analysis_start = design.analysis_start
        if analysis_start is None:
            return self._without_window(design.includes_pre_entry_churners)

        n_pre = int((design.origin < analysis_start).sum())
        if n_pre == 0:
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                "All origins fall on or after analysis_start; no left-truncation.",
            )

        incl = design.includes_pre_entry_churners
        start = analysis_start.date()
        details = {"n_pre_window": n_pre, "analysis_start": str(start)}

        if incl is True:
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                f"{n_pre} customers predate analysis_start ({start}), but the population is "
                "complete back to origin (Full Historical Cohort) -- no truncation.",
                details=details,
            )

        if incl is False:
            return CheckResult(
                self.id,
                Status.BLOCK,
                self.title,
                f"{n_pre} customers have origins before analysis_start ({start}) and "
                "pre-entry churners are excluded, but delayed entry is not modeled. Their "
                "risk sets are wrong and retention/LTV will be biased upward.",
                remediation=(
                    "Model these customers with delayed entry -- set event_observed_from "
                    "(the date event recording became reliable) or entry_col so they enter "
                    "the risk set at their true tenure -- or, if event history is genuinely "
                    "complete back to origin, set includes_pre_entry_churners=True."
                ),
                details=details,
            )

        # incl is None -> completeness unknown; warn and ask for attestation.
        return self._ask(n_pre, start, details)

    def _without_window(self, incl) -> CheckResult:
        """No ``analysis_start``: the data cannot say who predates the window; use attestation."""
        if incl is True:
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                "Event history is attested complete back to origin (Full Historical Cohort).",
            )
        if incl is False:
            return CheckResult(
                self.id,
                Status.BLOCK,
                self.title,
                "Pre-entry churners are declared missing, but delayed entry is not modeled. "
                "Customers who signed up before event recording began are counted from tenure 0, "
                "where their early churns could never have been seen -- retention/LTV will be "
                "biased upward.",
                remediation=(
                    "Set event_observed_from (the date event recording became reliable) or "
                    "entry_col so those customers enter the risk set at their true tenure."
                ),
            )
        return CheckResult(
            self.id,
            Status.NOT_EVALUATED,
            self.title,
            "Not evaluated: nothing in the design says when churn records begin, and the data "
            "cannot reveal it -- churns that were never recorded leave no rows. If your records "
            "start after some customers signed up, retention/LTV is biased upward and this audit "
            "cannot see it.",
            remediation=(
                "Pass analysis_start (the date your churn records begin) so the audit can count "
                "the customers affected, or declare includes_pre_entry_churners=True if event "
                "history is complete back to every signup, or model delayed entry with "
                "event_observed_from / entry_col."
            ),
        )

    def _ask(self, n_pre: int, start, details: dict) -> CheckResult:
        return CheckResult(
            self.id,
            Status.WARN,
            self.title,
            f"{n_pre} customers have origins before analysis_start ({start}). If their "
            "pre-window churns are unobserved, retention/LTV is biased upward.",
            remediation=(
                "Confirm whether event history is complete back to origin "
                "(set includes_pre_entry_churners), or model delayed entry via "
                "event_observed_from / entry_col."
            ),
            details=details,
        )

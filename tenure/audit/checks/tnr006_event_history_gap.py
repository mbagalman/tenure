"""TNR006 -- Event-history gap: evidence of a window cut in the data itself.

TNR001 cannot see a window cut -- unrecorded churns leave no rows -- so it asks. But some cuts do
leave a footprint: churn that is simply *absent* before some date, while plenty of customers were
active and should have been churning. This check measures that.

Let ``D`` be the first recorded churn date. Estimate the churn hazard by tenure from what was
observed on or after ``D`` (delayed entry at ``D``, valid whatever happened earlier), then compute
``E``: the number of churns that hazard predicts in the person-time observed *before* ``D``. Zero
were seen, by construction. When records are complete, the first churn is just the first event of
the process and ``E`` is approximately Exp(1) -- so ``exp(-E)`` is a p-value for "this gap is
chance". A large ``E`` says records most likely begin near ``D``.

Evidence, not proof: it warns and never blocks. It also cannot see a cut whose start coincides
with the first signups, or a gap in the middle of the history. Delayed entry modeled at (or after)
the real cut removes the pre-``D`` exposure, so the corrected design passes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tenure._frame import ENTRY, EVENT, EXIT, ID, ORIGIN, unit_factor
from tenure.audit.base import AuditCheck
from tenure.audit.registry import register
from tenure.audit.report import CheckResult, Status

# exp(-E) below this -> warn. Under complete records E ~ Exp(1), so the false-alarm rate is 0.1%.
_P_THRESHOLD = 1e-3
# Too few churns to estimate the hazard -> no test.
_MIN_EVENTS = 10
# Hazard increments only where the risk set is at least this large (thin tails make E unstable;
# ignoring them can only understate E, i.e. err toward not warning).
_MIN_AT_RISK = 10
_EPS = 1e-9


def expected_churns_before_first(design) -> dict | None:
    """The TNR006 statistic for a design, or ``None`` when it cannot be computed.

    Returns ``first_churn_date``, ``expected`` (E), ``p_value`` (exp(-E)),
    ``n_active_before`` (customers with observed time before the first churn) and ``n_events``.
    """
    table = design.canonical
    event = table[EVENT].to_numpy(dtype=int)
    n_events = int(event.sum())
    if n_events < _MIN_EVENTS:
        return None
    factor = unit_factor(design.time_unit)
    origin_days = table[ORIGIN].to_numpy("datetime64[ns]").astype("int64") / 86400e9
    entry = table[ENTRY].to_numpy(dtype=float)
    # A row observed from tenure 0 is at risk AT 0 (a same-day cancellation is a churn at 0),
    # but the risk set is entry < t <= exit; nudge those entries just below 0 so it holds.
    at_risk_from = np.where(entry <= 0.0, -_EPS, entry)
    exit_ = table[EXIT].to_numpy(dtype=float)

    exit_days = origin_days + exit_ * factor
    first_day = exit_days[event == 1].min()
    t_first = (first_day - origin_days) / factor  # each row's tenure on the first churn date

    # Hazard from what was observed on/after the first churn date (events on that date count).
    post = exit_ >= t_first - _EPS
    post_entry = np.sort(np.maximum(at_risk_from[post], t_first[post] - _EPS))
    post_entry = np.where(post_entry <= 0.0, -_EPS, post_entry)
    post_exit = np.sort(exit_[post])
    times, deaths = np.unique(exit_[event == 1], return_counts=True)
    at_risk = np.searchsorted(post_entry, times, "left") - np.searchsorted(post_exit, times, "left")
    usable = at_risk >= _MIN_AT_RISK
    if not usable.any():
        return None
    increments = np.where(usable, deaths / np.maximum(at_risk, 1), 0.0)
    cum_hazard = np.cumsum(increments)
    support = times[usable].max()

    def cumulative(x: np.ndarray) -> np.ndarray:
        # H(x): the sum of hazard jumps at event times <= x.
        idx = np.searchsorted(times, np.minimum(x, support), "right") - 1
        return np.where(idx >= 0, cum_hazard[np.clip(idx, 0, None)], 0.0)

    # Each row's observed time before the first churn date: (entry, min(exit, t_first)). A row
    # exiting earlier is at risk AT its exit (H(exit)); a row still present on the first churn
    # date stops just before it (H(t_first-)) -- churns ON that date are not "before" it.
    exits_early = exit_ < t_first - _EPS
    before = np.minimum(exit_, t_first) > entry + _EPS
    # H(t_first - eps) = H(t_first-), robust to float round-off in t_first.
    upper_h = np.where(exits_early, cumulative(exit_), cumulative(t_first - _EPS))
    expected = float(np.clip(upper_h - cumulative(at_risk_from), 0, None)[before].sum())
    return {
        "first_churn_date": pd.Timestamp(round(first_day * 86400e9)).normalize(),
        "expected": expected,
        "p_value": float(np.exp(-expected)),
        "n_active_before": int(table.loc[before, ID].nunique()),
        "n_events": n_events,
        # Every recorded churn falls on the first churn date: the calendar looks reconstructed
        # from a single snapshot (including interval tables whose churns all land on one date),
        # so "when" carries no information of its own.
        "single_exit_date": bool(np.all(np.abs(exit_days[event == 1] - first_day) < 1e-6)),
    }


@register
class EventHistoryGapCheck(AuditCheck):
    id = "TNR006"
    title = "Event-history gap (window-cut evidence)"

    def evaluate(self, design) -> CheckResult | None:
        stat = expected_churns_before_first(design)
        if stat is None:
            return CheckResult(
                self.id,
                Status.NOT_EVALUATED,
                self.title,
                f"Not evaluated: too few churns (fewer than {_MIN_EVENTS}, or too thin a risk set) "
                "to test for a gap in the event history.",
                remediation=(
                    "Nothing to declare -- the test needs more recorded churn. A gap in the event "
                    "history cannot be ruled out from this data; TNR001's question still applies."
                ),
            )
        first = stat["first_churn_date"].date()
        details = {**stat, "first_churn_date": str(first)}
        if stat["p_value"] >= _P_THRESHOLD:
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                f"No unexplained gap before the first recorded churn ({first}): about "
                f"{stat['expected']:.1f} churn(s) would be expected earlier, which is "
                "consistent with chance.",
                details=details,
            )
        p = stat["p_value"]
        p_text = f"{p:.0e}" if p > 0 else "< 1e-300"
        attested = design.includes_pre_entry_churners is True
        message = (
            f"No churn is recorded before {first}, yet {stat['n_active_before']} customers were "
            "active earlier. At the churn rates seen from that date on, about "
            f"{stat['expected']:,.0f} churns would be expected before it (chance of none: "
            f"{p_text})."
        )
        if stat["single_exit_date"]:
            message += (
                f" Every recorded churn in this table falls on {first}, so the dates look "
                "reconstructed from a single snapshot. Either the churn label covers only a "
                "recent window (earlier churners are missing, and retention/LTV is biased upward), "
                "or real churn dates were never recorded; the data cannot say which."
            )
            remediation = (
                "Find out from the data's source what the churn label covers. If it means "
                "'churned within the last N days', observe every customer for only that window: "
                "pass event_observed_from=<snapshot - N days>. If churned customers' full "
                "lifetimes are recorded (only their dates were lost), declare "
                "includes_pre_entry_churners=True and keep this warning on the record."
            )
        else:
            message += (
                f" That is the footprint of churn records that begin around {first}: earlier "
                "churners are missing, and retention/LTV is biased upward."
            )
            day_before = (pd.Timestamp(first) - pd.to_timedelta(1, unit="D")).date()
            remediation = (
                f"Find out when churn recording really began. If it was around {first}, pass "
                f"event_observed_from={str(first)!r} (or {str(day_before)!r} if churns occurred "
                f"on {first} itself, since delayed-entry risk sets are left-open (entry, exit]) "
                "along with analysis_start so earlier signups enter the risk set when "
                "observation began. If churn genuinely could not happen before "
                f"{first} (e.g. no cancellations allowed), delayed entry from that date "
                "is still the correct design."
            )
        if attested and stat["single_exit_date"]:
            message += (
                " The data can neither confirm nor contradict the declaration "
                "includes_pre_entry_churners=True."
            )
        elif attested:
            message += " This contradicts the declaration includes_pre_entry_churners=True."
        return CheckResult(
            self.id, Status.WARN, self.title, message, remediation=remediation, details=details
        )

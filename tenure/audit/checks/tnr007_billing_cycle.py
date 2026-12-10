"""TNR007 -- Billing-cycle clustering & renewal-schedule alignment (exposure-aware, warn-only).

Subscription cohorts billed on fixed cycles (monthly, quarterly, semiannual, annual) typically
exhibit sharp churn spikes on renewal boundaries alongside lower off-cycle churn. Modeling such
a cohort with a pooled continuous-time model without billing-cycle awareness can distort both
risk timing and upfront vs. pro-rated LTV; conversely, declaring a billing schedule whose anchor
is systematically shifted (e.g. by a 7-day dunning grace period) misclassifies renewal churn as
off-cycle churn.

This check is **exposure-aware** and **warn-only** (never blocks):
- It compares observed boundary churn against the exact exposure-weighted expectation over
  observed ``(entry, exit]`` calendar intervals (accounting for delayed entry and right censoring),
  never raw unnormalized tenure histograms.
- It guards against calendar day-of-month date heaping (e.g. a CRM rounding every churn date to
  the 1st of the month while signups are spread across the month).
- When ``billing_cycle_col`` is absent: warns if churns cluster strongly on periodic renewal
  multiples above smooth expectation.
- When ``billing_cycle_col`` is present: reports the observed renewal-boundary vs. off-cycle
  split across observed renewal opportunities, and warns if churns cluster at a systematic
  non-zero day shift away from the declared renewal dates.
- Returns ``Status.NOT_EVALUATED`` when schedule alignment cannot be tested (too few events, too
  few renewal opportunities, single-snapshot exit calendar, or calendar day-of-month heaping).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from tenure._billing import add_calendar_months, next_renewal_after, renewal_dates_in_window
from tenure._frame import ENTRY, EVENT, EXIT, ORIGIN, unit_factor
from tenure.audit.base import AuditCheck
from tenure.audit.registry import register
from tenure.audit.report import CheckResult, Status

_MIN_EVENTS = 20
_MIN_OPPORTUNITIES = 15
_UNDECLARED_TOL_DAYS = 2
_DECLARED_TOL_DAYS = 3
_SHIFT_MIN_DAYS = 4
_SHIFT_MAX_DAYS = 11
_SHIFT_HALF_WIDTH = 2
_P_THRESHOLD = 1e-4
_MIN_LIFT_UNDECLARED = 1.75
_MIN_LIFT_SHIFTED = 2.0


def _reconstruct_dates(
    table: pd.DataFrame, time_unit: str
) -> tuple[pd.Series, pd.Series, pd.Series]:
    factor = unit_factor(time_unit)
    origins = pd.to_datetime(table[ORIGIN])
    entries = table[ENTRY].to_numpy(dtype=float)
    exits = table[EXIT].to_numpy(dtype=float)
    s_dates = (origins + pd.to_timedelta(entries * factor, unit="D")).dt.round("ms")
    e_dates = (origins + pd.to_timedelta(exits * factor, unit="D")).dt.round("ms")
    return origins, s_dates, e_dates


def _is_date_heaped(
    origins: pd.Series, e_dates: pd.Series, event_mask: np.ndarray
) -> tuple[bool, int]:
    """Detect CRM calendar day-of-month rounding (e.g. all churns recorded on day 1 of the month
    while signups are spread across days 1..28)."""
    ev_days = e_dates.loc[event_mask].dt.day.to_numpy()
    orig_days = origins.dt.day.to_numpy()
    if ev_days.size == 0:
        return False, 0
    vals, counts = np.unique(ev_days, return_counts=True)
    top_idx = int(np.argmax(counts))
    top_day = int(vals[top_idx])
    ev_share = float(counts[top_idx]) / float(ev_days.size)
    orig_share = float(np.mean(orig_days == top_day))
    # Severe day-of-month concentration on exits that is NOT mirrored in origin dates
    heaped = ev_share >= 0.70 and orig_share <= 0.35
    return heaped, top_day


def _interval_boundary_overlap_days(
    anchor: pd.Timestamp,
    c_months: int,
    s_date: pd.Timestamp,
    e_date: pd.Timestamp,
    *,
    shift_days: int = 0,
    half_width_days: int = 2,
) -> float:
    """Exact overlap (in days) between ``(s_date, e_date]`` and shifted renewal windows
    ``[r + shift - half_width, r + shift + half_width]`` (inclusive discrete-day width
    ``2 * half_width + 1`` clipped to the observed interval)."""
    if e_date <= s_date:
        return 0.0
    pad = pd.to_timedelta(abs(shift_days) + half_width_days + 2, unit="D")
    renewals = renewal_dates_in_window(
        anchor,
        c_months,
        s_date - pad,
        e_date + pad,
        include_start=True,
        include_end=True,
    )
    if not renewals:
        return 0.0
    # Discrete day boundaries on (s_date, e_date]: align to [s_date, e_date] continuous span
    # with each boundary window having effective width (2 * half_width_days + 1) days centered on
    # r + shift_days (matching |day - (r + shift)| <= half_width_days on integer dates).
    w_half = pd.to_timedelta(half_width_days + 0.5, unit="D")
    shift = pd.to_timedelta(shift_days, unit="D")
    total = 0.0
    prev_hi: pd.Timestamp | None = None
    for r in renewals:
        center = r + shift
        lo = max(s_date, center - w_half)
        hi = min(e_date, center + w_half)
        if prev_hi is not None and lo < prev_hi:
            lo = prev_hi
        if hi > lo:
            total += (hi - lo).total_seconds() / 86400.0
            prev_hi = hi
    return total


def _nearest_renewal_offset_days(
    anchor: pd.Timestamp,
    c_months: int,
    s_date: pd.Timestamp,
    e_date: pd.Timestamp,
) -> float | None:
    """Signed offset ``(e_date - r)`` in days to the nearest scheduled renewal ``r > s_date``
    (or ``r`` closest to ``e_date`` within the observed spell)."""
    # Find largest renewal <= e_date and smallest renewal > e_date
    nxt = next_renewal_after(anchor, c_months, e_date)
    # Walk back one cycle from nxt to get the renewal at or before e_date
    month_diff = (nxt.year - anchor.year) * 12 + (nxt.month - anchor.month)
    k_prev = month_diff // c_months - 1
    prev_r = add_calendar_months(anchor, k_prev * c_months) if k_prev >= 1 else None
    while prev_r is not None and prev_r > e_date and k_prev > 1:
        k_prev -= 1
        prev_r = add_calendar_months(anchor, k_prev * c_months)

    cand_prev = prev_r if (prev_r is not None and prev_r > s_date) else None
    cand_next = nxt if nxt > s_date else None
    if cand_prev is None and cand_next is None:
        return None
    if cand_prev is not None and cand_next is not None:
        d_prev = (e_date - cand_prev).total_seconds() / 86400.0
        d_next = (e_date - cand_next).total_seconds() / 86400.0  # negative
        return d_prev if abs(d_prev) <= abs(d_next) else d_next
    chosen = cand_prev if cand_prev is not None else cand_next
    return (e_date - chosen).total_seconds() / 86400.0


def evaluate_billing_cycle_alignment(design) -> dict:
    """Compute exposure-aware TNR007 renewal-clustering and alignment diagnostics."""
    table = design.canonical
    events = table[EVENT].to_numpy(dtype=int)
    n_events = int(events.sum())
    if n_events < _MIN_EVENTS:
        return {"status": "not_evaluated", "reason": "too_few_events", "n_events": n_events}

    origins, s_dates, e_dates = _reconstruct_dates(table, design.time_unit)
    ev_mask = events == 1
    ev_norm_days = e_dates.loc[ev_mask].dt.normalize().nunique()
    if ev_norm_days <= 1:
        return {
            "status": "not_evaluated",
            "reason": "single_exit_date",
            "n_events": n_events,
        }

    heaped, heap_day = _is_date_heaped(origins, e_dates, ev_mask)
    if heaped:
        return {
            "status": "not_evaluated",
            "reason": "date_heaping",
            "heaped_day_of_month": heap_day,
            "n_events": n_events,
        }

    billing_cycle_col = getattr(design, "billing_cycle_col", None)
    cycle_anchor_col = getattr(design, "cycle_anchor_col", None)
    cycle_months_map = dict(getattr(design, "cycle_months", None) or {})

    if billing_cycle_col is None:
        return _evaluate_undeclared(origins, s_dates, e_dates, events, n_events)

    return _evaluate_declared(
        table,
        s_dates,
        e_dates,
        events,
        n_events,
        billing_cycle_col=billing_cycle_col,
        cycle_anchor_col=cycle_anchor_col,
        cycle_months_map=cycle_months_map,
    )


def _evaluate_undeclared(
    origins: pd.Series,
    s_dates: pd.Series,
    e_dates: pd.Series,
    events: np.ndarray,
    n_events: int,
) -> dict:
    """Mode 1: no billing_cycle_col declared -- test for periodic monthly-multiple clustering
    above exact exposure-weighted expectation."""
    total_days = 0.0
    boundary_days = 0.0
    n_opps = 0
    n_boundary_events = 0
    n_eval_events = 0

    for i in range(len(events)):
        o = origins.iat[i]
        s = s_dates.iat[i]
        e = e_dates.iat[i]
        if e <= s:
            continue
        dur_d = (e - s).total_seconds() / 86400.0
        total_days += dur_d
        boundary_days += _interval_boundary_overlap_days(
            o, 1, s, e, shift_days=0, half_width_days=_UNDECLARED_TOL_DAYS
        )
        n_opps += len(renewal_dates_in_window(o, 1, s, e, include_start=False, include_end=True))
        if events[i] == 1:
            n_eval_events += 1
            off = _nearest_renewal_offset_days(o, 1, s, e)
            if off is not None and abs(off) <= _UNDECLARED_TOL_DAYS + 1e-6:
                n_boundary_events += 1

    if n_opps < _MIN_OPPORTUNITIES or total_days <= 0.0 or n_eval_events < _MIN_EVENTS:
        return {
            "status": "not_evaluated",
            "reason": "too_few_opportunities",
            "n_events": n_events,
            "n_opportunities": n_opps,
        }

    p_exp = float(np.clip(boundary_days / total_days, 1e-6, 1.0 - 1e-6))
    obs_share = n_boundary_events / n_eval_events
    lift = obs_share / p_exp
    p_val = float(binomtest(n_boundary_events, n_eval_events, p_exp, alternative="greater").pvalue)

    warn = p_val < _P_THRESHOLD and lift >= _MIN_LIFT_UNDECLARED
    return {
        "status": "warn" if warn else "pass",
        "mode": "undeclared",
        "n_events": n_eval_events,
        "n_opportunities": n_opps,
        "n_boundary_events": n_boundary_events,
        "observed_boundary_share": obs_share,
        "expected_boundary_share": p_exp,
        "enrichment_lift": lift,
        "p_value": p_val,
    }


def _evaluate_declared(
    table: pd.DataFrame,
    s_dates: pd.Series,
    e_dates: pd.Series,
    events: np.ndarray,
    n_events: int,
    *,
    billing_cycle_col: str,
    cycle_anchor_col: str | None,
    cycle_months_map: dict[str, int],
) -> dict:
    """Mode 2: billing_cycle_col declared -- report renewal vs. off-cycle split and check for
    systematic non-zero schedule shift (e.g. grace/dunning lag or shifted cycle anchor)."""
    anchors = (
        pd.to_datetime(table[cycle_anchor_col])
        if (cycle_anchor_col is not None and cycle_anchor_col in table.columns)
        else pd.to_datetime(table[ORIGIN])
    )
    cycles = table[billing_cycle_col].astype(str).to_numpy()

    n_opps = 0
    total_days = 0.0
    n_renewal_events = 0
    n_off_cycle_events = 0
    offsets: list[float] = []
    row_meta: list[tuple[pd.Timestamp, int, pd.Timestamp, pd.Timestamp]] = []

    for i in range(len(events)):
        s = s_dates.iat[i]
        e = e_dates.iat[i]
        if e <= s:
            continue
        anc = anchors.iat[i]
        c_mo = int(cycle_months_map[cycles[i]])
        dur_d = (e - s).total_seconds() / 86400.0
        total_days += dur_d
        n_opps += len(
            renewal_dates_in_window(anc, c_mo, s, e, include_start=False, include_end=True)
        )
        row_meta.append((anc, c_mo, s, e))
        if events[i] == 1:
            off = _nearest_renewal_offset_days(anc, c_mo, s, e)
            if off is not None:
                offsets.append(off)
                if abs(off) <= _DECLARED_TOL_DAYS + 1e-6:
                    n_renewal_events += 1
                else:
                    n_off_cycle_events += 1
            else:
                n_off_cycle_events += 1

    n_eval_events = n_renewal_events + n_off_cycle_events
    if n_opps < _MIN_OPPORTUNITIES or total_days <= 0.0 or n_eval_events < _MIN_EVENTS:
        return {
            "status": "not_evaluated",
            "reason": "too_few_opportunities",
            "n_events": n_events,
            "n_opportunities": n_opps,
        }

    # Check whether churns cluster at a systematic non-zero day shift (4..11 days before/after
    # declared renewal) more strongly than at delta == 0 (e.g. billing/grace lag or wrong anchor).
    off_arr = np.asarray(offsets, dtype=float)
    best_shift: int | None = None
    best_shifted_count = 0
    best_p = 1.0
    best_lift = 1.0

    # Candidate non-zero day shifts in [-11..-4, +4..+11] (16 shifts; Bonferroni-adjusted)
    candidate_shifts = [
        *range(-_SHIFT_MAX_DAYS, -_SHIFT_MIN_DAYS + 1),
        *range(_SHIFT_MIN_DAYS, _SHIFT_MAX_DAYS + 1),
    ]
    shifted_pool = off_arr[
        (np.abs(off_arr) > _DECLARED_TOL_DAYS)
        & (np.abs(off_arr) <= _SHIFT_MAX_DAYS + _SHIFT_HALF_WIDTH)
    ]
    best_p_raw = 1.0
    if shifted_pool.size >= 10:
        for shift in candidate_shifts:
            cnt = int(np.sum(np.abs(off_arr - shift) <= _SHIFT_HALF_WIDTH + 1e-6))
            if cnt > best_shifted_count:
                best_shifted_count = cnt
                best_shift = shift

        if best_shift is not None and best_shifted_count > n_renewal_events:
            shifted_days = sum(
                _interval_boundary_overlap_days(
                    anc, c_mo, s, e, shift_days=best_shift, half_width_days=_SHIFT_HALF_WIDTH
                )
                for anc, c_mo, s, e in row_meta
            )
            p_exp_shift = float(np.clip(shifted_days / total_days, 1e-6, 1.0 - 1e-6))
            best_lift = (best_shifted_count / n_eval_events) / p_exp_shift
            best_p_raw = float(
                binomtest(
                    best_shifted_count, n_eval_events, p_exp_shift, alternative="greater"
                ).pvalue
            )
            best_p = min(best_p_raw * len(candidate_shifts), 1.0)

    misaligned = (
        best_shift is not None
        and best_shifted_count > n_renewal_events
        and best_p < _P_THRESHOLD
        and best_lift >= _MIN_LIFT_SHIFTED
    )
    renewal_share = n_renewal_events / n_eval_events
    return {
        "status": "warn" if misaligned else "pass",
        "mode": "declared",
        "n_events": n_eval_events,
        "n_opportunities": n_opps,
        "n_renewal_events": n_renewal_events,
        "n_off_cycle_events": n_off_cycle_events,
        "renewal_event_share": renewal_share,
        "suspected_shift_days": best_shift if misaligned else None,
        "shifted_event_count": best_shifted_count if misaligned else 0,
        "shift_enrichment_lift": best_lift if misaligned else None,
        "shift_p_value": best_p if misaligned else None,
        "shift_p_value_raw": best_p_raw if misaligned else None,
    }


@register
class BillingCycleClusteringCheck(AuditCheck):
    id = "TNR007"
    title = "Billing-cycle clustering & renewal alignment"

    def evaluate(self, design) -> CheckResult | None:
        stat = evaluate_billing_cycle_alignment(design)
        if stat["status"] == "not_evaluated":
            reason = stat["reason"]
            if reason == "too_few_events":
                msg = (
                    f"Not evaluated: too few churn events ({stat['n_events']} < {_MIN_EVENTS}) "
                    "to assess renewal-boundary clustering."
                )
            elif reason == "single_exit_date":
                msg = (
                    "Not evaluated: every churn falls on a single calendar date (snapshot-style "
                    "exit calendar), so renewal-boundary alignment cannot be tested."
                )
            elif reason == "date_heaping":
                msg = (
                    f"Not evaluated: churn dates are heavily heaped on day "
                    f"{stat['heaped_day_of_month']} of the month (while signups are not), so "
                    "renewal-boundary alignment cannot be separated from date rounding."
                )
            else:
                msg = (
                    f"Not evaluated: too few observed renewal opportunities "
                    f"({stat.get('n_opportunities', 0)} < {_MIN_OPPORTUNITIES}) to test schedule "
                    "alignment."
                )
            return CheckResult(
                self.id,
                Status.NOT_EVALUATED,
                self.title,
                msg,
                remediation=(
                    "Nothing to declare -- if accounts bill on fixed cycles (monthly/quarterly/"
                    "annual), pass billing_cycle_col (and cycle_anchor_col if needed) once enough "
                    "real exit dates across renewal boundaries are recorded."
                ),
                details=stat,
            )

        if stat["mode"] == "undeclared":
            if stat["status"] == "pass":
                return CheckResult(
                    self.id,
                    Status.PASS,
                    self.title,
                    f"No excess churn clustering on monthly renewal multiples "
                    f"({stat['observed_boundary_share']:.1%} observed vs. "
                    f"{stat['expected_boundary_share']:.1%} exposure-weighted expectation across "
                    f"{stat['n_opportunities']:,} renewal opportunities).",
                    details=stat,
                )
            p_text = f"{stat['p_value']:.0e}" if stat["p_value"] > 0 else "< 1e-300"
            return CheckResult(
                self.id,
                Status.WARN,
                self.title,
                f"Churn clusters strongly on periodic renewal boundaries: "
                f"{stat['n_boundary_events']}/{stat['n_events']} churns "
                f"({stat['observed_boundary_share']:.1%}) fall within +/-{_UNDECLARED_TOL_DAYS} "
                f"days of a monthly anniversary vs. {stat['expected_boundary_share']:.1%} "
                f"expected from observed exposure ({stat['enrichment_lift']:.2f}x lift, "
                f"p={p_text}). "
                "Pooling fixed-cycle subscribers into a smooth continuous-time model can miss "
                "renewal spikes and distort upfront LTV.",
                remediation=(
                    "Pass billing_cycle_col (and cycle_anchor_col if renewal phase differs from "
                    "origin) when building StudyDesign, then fit DiscreteHazard and use "
                    "billing_timing='upfront' if cycles are billed non-refundably upfront."
                ),
                details=stat,
            )

        # mode == "declared"
        ren_pct = stat["renewal_event_share"]
        if stat["status"] == "pass":
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                f"Declared billing schedule alignment looks consistent across "
                f"{stat['n_opportunities']:,} observed renewal opportunities: "
                f"{stat['n_renewal_events']}/{stat['n_events']} churns ({ren_pct:.1%}) fall "
                f"within +/-{_DECLARED_TOL_DAYS} days of a scheduled renewal and "
                f"{stat['n_off_cycle_events']} ({1.0 - ren_pct:.1%}) occur off-cycle.",
                details=stat,
            )

        shift = stat["suspected_shift_days"]
        sign = "+" if shift > 0 else ""
        p_text = f"{stat['shift_p_value']:.0e}" if stat["shift_p_value"] > 0 else "< 1e-300"
        return CheckResult(
            self.id,
            Status.WARN,
            self.title,
            f"Declared renewal schedule may be systematically shifted by ~{sign}{shift} day(s): "
            f"{stat['shifted_event_count']}/{stat['n_events']} churns cluster around "
            f"{sign}{shift} days from scheduled renewal ({stat['shift_enrichment_lift']:.2f}x "
            f"exposure lift, p={p_text}), exceeding the {stat['n_renewal_events']} churns within "
            f"+/-{_DECLARED_TOL_DAYS} days of the declared renewal date.",
            remediation=(
                f"Check whether churn timestamps include a ~{abs(shift)}-day billing/dunning "
                f"grace period (in which case increase "
                f"DiscreteHazard(renewal_tolerance={abs(shift) + 1})) "
                "or whether cycle_anchor_col is offset from the true billing renewal date."
            ),
            details=stat,
        )

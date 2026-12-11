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

from tenure._billing import (
    add_calendar_months,
    add_calendar_months_days,
    bracket_renewal_steps,
    decompose_timestamps,
    next_renewal_after,
    renewal_dates_in_window,
)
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
    (or ``r`` closest to ``e_date`` within the observed spell). Works whether ``anchor`` is before,
    inside, or after ``(s_date, e_date]`` (including ``k <= 0`` when ``cycle_anchor_col`` is a
    renewal date inside or after the observation window)."""
    # Find largest renewal <= e_date and smallest renewal > e_date
    nxt = next_renewal_after(anchor, c_months, e_date)
    month_diff = (nxt.year - anchor.year) * 12 + (nxt.month - anchor.month)
    k_prev = month_diff // c_months - 1
    prev_r = add_calendar_months(anchor, k_prev * c_months)
    while prev_r > e_date:
        k_prev -= 1
        prev_r = add_calendar_months(anchor, k_prev * c_months)

    cand_prev = prev_r if prev_r > s_date else None
    cand_next = nxt if nxt > s_date else None
    if cand_prev is None and cand_next is None:
        return None
    if cand_prev is not None and cand_next is not None:
        d_prev = (e_date - cand_prev).total_seconds() / 86400.0
        d_next = (e_date - cand_next).total_seconds() / 86400.0  # negative
        return d_prev if abs(d_prev) <= abs(d_next) else d_next
    chosen = cand_prev if cand_prev is not None else cand_next
    return (e_date - chosen).total_seconds() / 86400.0


def _vectorized_boundary_overlap_days(
    a_year: np.ndarray,
    a_month: np.ndarray,
    a_day: np.ndarray,
    a_tod: np.ndarray,
    c_months: np.ndarray,
    s_days: np.ndarray,
    e_days: np.ndarray,
    *,
    shift_days: int = 0,
    half_width_days: int = 2,
) -> float:
    """Vectorized exact total overlap (in days) across all rows between ``(s_days, e_days]`` and
    disjoint shifted renewal windows ``[r(k) + shift - w_half, r(k) + shift + w_half]``.

    Because ``c_months >= 1`` (minimum spacing 28 days) and ``2 * w_half <= 7 < 28``, consecutive
    windows never overlap and every interior renewal ``k_first < k < k_last`` lies strictly inside
    ``(s_days, e_days)``, giving exact ``O(1)`` time per subject regardless of tenure span.
    """
    if len(s_days) == 0:
        return 0.0
    w_half = float(half_width_days) + 0.5
    shift = float(shift_days)
    k_first = bracket_renewal_steps(
        a_year, a_month, a_day, a_tod, c_months, s_days - shift - w_half, find="first_gt"
    )
    k_last = bracket_renewal_steps(
        a_year, a_month, a_day, a_tod, c_months, e_days - shift + w_half, find="last_lt"
    )
    has_any = k_last >= k_first
    if not np.any(has_any):
        return 0.0

    r_first = add_calendar_months_days(a_year, a_month, a_day, a_tod, k_first * c_months) + shift
    ov_first = np.maximum(
        0.0, np.minimum(e_days, r_first + w_half) - np.maximum(s_days, r_first - w_half)
    )
    total = np.where(has_any, ov_first, 0.0)

    has_multi = k_last > k_first
    if np.any(has_multi):
        r_last = add_calendar_months_days(a_year, a_month, a_day, a_tod, k_last * c_months) + shift
        ov_last = np.maximum(
            0.0, np.minimum(e_days, r_last + w_half) - np.maximum(s_days, r_last - w_half)
        )
        n_interior = np.maximum(k_last - k_first - 1, 0).astype(np.float64)
        total = total + np.where(has_multi, ov_last + n_interior * (2.0 * w_half), 0.0)
    return float(np.sum(total))


def _vectorized_nearest_offsets(
    a_year: np.ndarray,
    a_month: np.ndarray,
    a_day: np.ndarray,
    a_tod: np.ndarray,
    c_months: np.ndarray,
    s_days: np.ndarray,
    e_days: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized signed offset ``(e_days - r)`` to nearest renewal ``r > s_days`` (allowing
    ``k <= 0`` when ``anchor`` lies inside or after the observation window)."""
    k_prev = bracket_renewal_steps(a_year, a_month, a_day, a_tod, c_months, e_days, find="last_le")
    prev_r = add_calendar_months_days(a_year, a_month, a_day, a_tod, k_prev * c_months)
    nxt_r = add_calendar_months_days(a_year, a_month, a_day, a_tod, (k_prev + 1) * c_months)

    prev_ok = prev_r > s_days
    nxt_ok = nxt_r > s_days
    valid = prev_ok | nxt_ok

    d_prev = e_days - prev_r  # >= 0
    d_next = e_days - nxt_r  # < 0
    use_prev = prev_ok & (~nxt_ok | (np.abs(d_prev) <= np.abs(d_next)))
    offsets = np.where(use_prev, d_prev, d_next)
    return offsets, valid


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
    o_year, o_month, o_day, o_tod, _ = decompose_timestamps(origins)
    _, _, _, _, s_days = decompose_timestamps(s_dates)
    _, _, _, _, e_days = decompose_timestamps(e_dates)

    pos = e_days > s_days
    if not np.any(pos):
        return {
            "status": "not_evaluated",
            "reason": "too_few_opportunities",
            "n_events": n_events,
            "n_opportunities": 0,
        }

    oy = o_year[pos]
    om = o_month[pos]
    od = o_day[pos]
    ot = o_tod[pos]
    sd = s_days[pos]
    ed = e_days[pos]
    ev = events[pos] == 1
    ones = np.ones(len(sd), dtype=np.int64)

    total_days = float(np.sum(ed - sd))
    boundary_days = _vectorized_boundary_overlap_days(
        oy, om, od, ot, ones, sd, ed, shift_days=0, half_width_days=_UNDECLARED_TOL_DAYS
    )
    k_lo = bracket_renewal_steps(oy, om, od, ot, ones, sd, find="first_gt")
    k_hi = bracket_renewal_steps(oy, om, od, ot, ones, ed, find="last_le")
    n_opps = int(np.sum(np.maximum(0, k_hi - k_lo + 1)))

    n_eval_events = int(np.sum(ev))
    if n_eval_events > 0:
        offsets, valid = _vectorized_nearest_offsets(
            oy[ev], om[ev], od[ev], ot[ev], ones[ev], sd[ev], ed[ev]
        )
        n_boundary_events = int(np.sum(valid & (np.abs(offsets) <= _UNDECLARED_TOL_DAYS + 1e-6)))
    else:
        n_boundary_events = 0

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
    c_months_all = (
        table[billing_cycle_col].astype(str).map(cycle_months_map).to_numpy(dtype=np.int64)
    )

    a_year, a_month, a_day, a_tod, _ = decompose_timestamps(anchors)
    _, _, _, _, s_days = decompose_timestamps(s_dates)
    _, _, _, _, e_days = decompose_timestamps(e_dates)

    pos = e_days > s_days
    if not np.any(pos):
        return {
            "status": "not_evaluated",
            "reason": "too_few_opportunities",
            "n_events": n_events,
            "n_opportunities": 0,
        }

    ay = a_year[pos]
    am = a_month[pos]
    ad = a_day[pos]
    at = a_tod[pos]
    cm = c_months_all[pos]
    sd = s_days[pos]
    ed = e_days[pos]
    ev = events[pos] == 1

    total_days = float(np.sum(ed - sd))
    k_lo = bracket_renewal_steps(ay, am, ad, at, cm, sd, find="first_gt")
    k_hi = bracket_renewal_steps(ay, am, ad, at, cm, ed, find="last_le")
    n_opps = int(np.sum(np.maximum(0, k_hi - k_lo + 1)))

    n_eval_events = int(np.sum(ev))
    if n_eval_events > 0:
        offsets_all, valid = _vectorized_nearest_offsets(
            ay[ev], am[ev], ad[ev], at[ev], cm[ev], sd[ev], ed[ev]
        )
        off_arr = offsets_all[valid]
        n_renewal_events = int(np.sum(np.abs(off_arr) <= _DECLARED_TOL_DAYS + 1e-6))
        n_off_cycle_events = n_eval_events - n_renewal_events
    else:
        off_arr = np.empty(0, dtype=float)
        n_renewal_events = 0
        n_off_cycle_events = 0

    if n_opps < _MIN_OPPORTUNITIES or total_days <= 0.0 or n_eval_events < _MIN_EVENTS:
        return {
            "status": "not_evaluated",
            "reason": "too_few_opportunities",
            "n_events": n_events,
            "n_opportunities": n_opps,
        }

    # Check whether churns cluster at a systematic non-zero day shift (4..11 days before/after
    # declared renewal) more strongly than at delta == 0 (e.g. billing/grace lag or wrong anchor).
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
            shifted_days = _vectorized_boundary_overlap_days(
                ay,
                am,
                ad,
                at,
                cm,
                sd,
                ed,
                shift_days=best_shift,
                half_width_days=_SHIFT_HALF_WIDTH,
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

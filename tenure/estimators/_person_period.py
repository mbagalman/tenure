"""Renewal-aware person-period expansion and exact discrete-time likelihood (T-19).

Expands compact ``StudyDesign`` rows (single-spell or interval, with or without
``billing_cycle_col``) into a base-period table separating:

1. **Point-in-time renewal opportunities** (``is_renewal_period == 1``, ``exposure == 1.0``) at
   each observed scheduled renewal timestamp ``r`` satisfying ``entry < r <= exit`` (or within
   ``renewal_tolerance`` of a churn event), per the Canonical Renewal-Timestamp Rule in
   ``docs/discrete-billing-plan.md``.
2. **Off-cycle exposure intervals** (``is_renewal_period == 0``, ``exposure in [0, 1]``) covering
   non-renewal calendar time split on base-period boundaries from ``origin``, capturing delayed
   entry, mid-period censoring, mid-period cadence/covariate switches, and off-cycle churns.

Also defines the exact two-component log-likelihood (``discrete_log_likelihood``) for both
``"cloglog"`` and ``"logit"`` links BEFORE the Newton-IRLS solver (T-20) is built:

- Renewal row (``is_renewal_period == 1``): Bernoulli trial with ``h = link_inv(eta)``.
- Off-cycle row (``is_renewal_period == 0``, exposure ``e > 0``):
  - ``cloglog``: ``h = 1 - exp(-e * exp(eta))`` (exact ``log(e)`` offset; invariant to splitting).
  - ``logit``: ``h = 1 - (1 + exp(eta)) ** (-e)`` (sub-period survival power law; reduces to
    ``sigmoid(eta)`` at ``e == 1`` and is ALSO invariant to splitting).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tenure._billing import (
    _DAYS_IN_MONTH,
    add_calendar_months,
    add_calendar_months_days,
    bracket_renewal_steps,
    decompose_timestamps,
    next_renewal_after,
)
from tenure._frame import ENTRY, EVENT, EXIT, ID, ORIGIN, unit_factor
from tenure.exceptions import TenureValidationError

_BASE_PERIODS = ("month", "week", "day")

PERSON_PERIOD_CORE_COLUMNS = [
    "id",
    "period",
    "period_start",
    "period_end",
    "event",
    "is_renewal_period",
    "is_off_cycle_event",
    "exposure",
    "cycle_months",
    "cycle_period",
]


@dataclass(frozen=True)
class PersonPeriodTable:
    """Expanded person-period table plus provenance for discrete-time estimation and audits."""

    table: pd.DataFrame
    base_period: str
    renewal_tolerance: float
    billing_cycle_col: str | None = None
    cycle_anchor_col: str | None = None
    cycle_months: dict[str, int] = field(default_factory=dict)
    carried_cols: list[str] = field(default_factory=list)


def _reconstruct_date(origin: pd.Timestamp, tenure_val: float, factor: float) -> pd.Timestamp:
    """Recover exact calendar date from ``origin + tenure * factor`` (rounded to 1ms to erase
    float64 round-off from ``time_unit='month'`` / ``'week'`` conversions)."""
    raw = origin + pd.to_timedelta(float(tenure_val) * factor, unit="D")
    return raw.round("ms")


def _period_boundary(origin: pd.Timestamp, k: int, base_period: str) -> pd.Timestamp:
    """Calendar timestamp of boundary ``k >= 0`` (period ``k`` spans ``(b_{k-1}, b_k]``)."""
    if base_period == "month":
        return add_calendar_months(origin, k)
    days = 7 * k if base_period == "week" else k
    return origin + pd.to_timedelta(days, unit="D")


def _period_index(origin: pd.Timestamp, ts: pd.Timestamp, base_period: str) -> int:
    """1-indexed tenure period ``k >= 1`` with ``b_{k-1} < ts <= b_k`` (1 if ``ts <= origin``)."""
    if ts <= origin:
        return 1
    if base_period == "month":
        k = (ts.year - origin.year) * 12 + (ts.month - origin.month)
        k = max(k, 1)
        while _period_boundary(origin, k - 1, base_period) >= ts and k > 1:
            k -= 1
        while _period_boundary(origin, k, base_period) < ts:
            k += 1
        return k
    step = 7.0 if base_period == "week" else 1.0
    delta_days = (ts - origin).total_seconds() / 86400.0
    k = max(int(np.ceil(delta_days / step)), 1)
    while _period_boundary(origin, k - 1, base_period) >= ts and k > 1:
        k -= 1
    while _period_boundary(origin, k, base_period) < ts:
        k += 1
    return k


def _cycle_position(anchor: pd.Timestamp, ts: pd.Timestamp, cycle_months: int) -> int:
    """1-indexed month position within the current billing cycle (``1..cycle_months``).

    For a scheduled renewal timestamp ``r``, returns ``cycle_months`` (end of the cycle).
    """
    if cycle_months <= 1:
        return 1
    month_diff = (ts.year - anchor.year) * 12 + (ts.month - anchor.month)
    # Find the largest k with add_calendar_months(anchor, k * cycle_months) < ts.
    k = month_diff // cycle_months
    while add_calendar_months(anchor, k * cycle_months) >= ts:
        k -= 1
    while add_calendar_months(anchor, (k + 1) * cycle_months) < ts:
        k += 1
    cycle_start = add_calendar_months(anchor, k * cycle_months)
    # Count which month (1..cycle_months) ts falls in within (cycle_start, cycle_end].
    pos = (ts.year - cycle_start.year) * 12 + (ts.month - cycle_start.month)
    pos = max(pos, 1)
    while pos > 1 and add_calendar_months(cycle_start, pos - 1) >= ts:
        pos -= 1
    while pos < cycle_months and add_calendar_months(cycle_start, pos) < ts:
        pos += 1
    return int(min(max(pos, 1), cycle_months))


def _classify_renewal_churn(
    renewals_in_win: list[pd.Timestamp],
    anchor: pd.Timestamp,
    cycle_months: int,
    s_date: pd.Timestamp,
    e_date: pd.Timestamp,
    tol: pd.Timedelta,
) -> pd.Timestamp | None:
    """Return the scheduled renewal timestamp ``r`` that a terminal churn at ``e_date`` belongs
    to, or ``None`` if the churn is off-cycle.

    Compares the last renewal in ``(s_date, e_date]`` (if any) against the next scheduled renewal
    strictly after ``e_date``; picks the closer one within ``tol`` (ties favor ``r <= e_date``).
    """
    prev_r = renewals_in_win[-1] if renewals_in_win else None
    next_r = next_renewal_after(anchor, cycle_months, e_date)
    # A churn cannot be attributed to a renewal on/before s_date (not observed in this interval).
    cand_prev = prev_r if (prev_r is not None and (e_date - prev_r) <= tol) else None
    cand_next = next_r if (next_r > s_date and (next_r - e_date) <= tol) else None

    if cand_prev is not None and cand_next is not None:
        return cand_prev if (e_date - cand_prev) <= (cand_next - e_date) else cand_next
    return cand_prev if cand_prev is not None else cand_next


def _emit_off_cycle_segments(
    rows_out: list[dict],
    *,
    cid,
    origin: pd.Timestamp,
    seg_start: pd.Timestamp,
    seg_end: pd.Timestamp,
    base_period: str,
    terminal_event: int,
    anchor: pd.Timestamp | None,
    c_months: int,
    carried_vals: dict,
) -> None:
    """Emit off-cycle rows splitting ``(seg_start, seg_end]`` across tenure base-period bounds."""
    if seg_end < seg_start:
        return
    if seg_end == seg_start:
        if terminal_event == 1:
            # Same-day churn (e.g. origin == churn_date): exact calendar exposure = 0.0.
            k = _period_index(origin, seg_end, base_period)
            c_pos = _cycle_position(anchor, seg_end, c_months) if (anchor and c_months > 0) else 0
            rows_out.append(
                {
                    "id": cid,
                    "period": k,
                    "period_start": seg_start,
                    "period_end": seg_end,
                    "event": 1,
                    "is_renewal_period": 0,
                    "is_off_cycle_event": True,
                    "exposure": 0.0,
                    "cycle_months": c_months,
                    "cycle_period": c_pos,
                    **carried_vals,
                }
            )
        return

    k_start = _period_index(origin, seg_start + pd.to_timedelta(1, unit="us"), base_period)
    k_end = _period_index(origin, seg_end, base_period)
    for k in range(k_start, k_end + 1):
        b_lo = _period_boundary(origin, k - 1, base_period)
        b_hi = _period_boundary(origin, k, base_period)
        lo = max(seg_start, b_lo)
        hi = min(seg_end, b_hi)
        if hi <= lo:
            continue
        period_secs = (b_hi - b_lo).total_seconds()
        exposure = (hi - lo).total_seconds() / period_secs
        is_last = k == k_end
        ev = int(terminal_event) if is_last else 0
        c_pos = _cycle_position(anchor, hi, c_months) if (anchor and c_months > 0) else 0
        rows_out.append(
            {
                "id": cid,
                "period": k,
                "period_start": lo,
                "period_end": hi,
                "event": ev,
                "is_renewal_period": 0,
                "is_off_cycle_event": bool(ev == 1),
                "exposure": float(exposure),
                "cycle_months": c_months,
                "cycle_period": c_pos,
                **carried_vals,
            }
        )


def _segmented_arange(starts: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand ``starts[i] .. starts[i] + counts[i] - 1`` into ``(src_idx, vals)`` without loops."""
    total = int(np.sum(counts))
    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    src = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    cum = np.cumsum(counts) - counts
    offsets = np.arange(total, dtype=np.int64) - np.repeat(cum, counts)
    vals = starts[src] + offsets
    return src, vals


def _period_boundary_days_vec(
    o_year: np.ndarray,
    o_month: np.ndarray,
    o_day: np.ndarray,
    o_tod: np.ndarray,
    o_days: np.ndarray,
    k: np.ndarray,
    base_period: str,
) -> np.ndarray:
    if base_period == "month":
        return add_calendar_months_days(o_year, o_month, o_day, o_tod, k)
    step = 7.0 if base_period == "week" else 1.0
    return o_days + k.astype(np.float64) * step


def _period_index_vec(
    o_year: np.ndarray,
    o_month: np.ndarray,
    o_day: np.ndarray,
    o_tod: np.ndarray,
    o_days: np.ndarray,
    ts_days: np.ndarray,
    base_period: str,
) -> np.ndarray:
    """Vectorized 1-indexed tenure period ``k >= 1`` with ``b_{k-1} < ts_days <= b_k``."""
    n = len(ts_days)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if base_period == "month":
        ones = np.ones(n, dtype=np.int64)
        k = bracket_renewal_steps(o_year, o_month, o_day, o_tod, ones, ts_days, find="last_lt") + 1
        return np.maximum(k, 1)
    step = 7.0 if base_period == "week" else 1.0
    k = np.maximum(np.ceil((ts_days - o_days) / step).astype(np.int64), 1)
    while True:
        too_high = (k > 1) & (o_days + (k - 1).astype(np.float64) * step >= ts_days)
        if not np.any(too_high):
            break
        k = np.where(too_high, k - 1, k)
    while True:
        too_low = o_days + k.astype(np.float64) * step < ts_days
        if not np.any(too_low):
            break
        k = np.where(too_low, k + 1, k)
    return k


def _cycle_position_vec(
    a_year: np.ndarray,
    a_month: np.ndarray,
    a_day: np.ndarray,
    a_tod: np.ndarray,
    c_months: np.ndarray,
    ts_days: np.ndarray,
) -> np.ndarray:
    """Vectorized 1-indexed month position (``1..c_months``) within current billing cycle."""
    n = len(ts_days)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    out = np.ones(n, dtype=np.int64)
    multi = c_months > 1
    if not np.any(multi):
        return out
    ay = a_year[multi]
    am = a_month[multi]
    ad = a_day[multi]
    at = a_tod[multi]
    cm = c_months[multi]
    td = ts_days[multi]

    k_cyc = bracket_renewal_steps(ay, am, ad, at, cm, td, find="last_lt")
    # Compute clamped (cs_year, cs_month, cs_day) of cycle_start = anchor + k_cyc * cm months
    tot = (ay * 12 + (am - 1)) + k_cyc * cm
    cs_year, m0 = np.divmod(tot, 12)
    cs_month = m0 + 1
    is_leap = ((cs_year % 4 == 0) & (cs_year % 100 != 0)) | (cs_year % 400 == 0)
    cs_day = np.minimum(ad, _DAYS_IN_MONTH[cs_month] + ((cs_month == 2) & is_leap))

    ones = np.ones(len(td), dtype=np.int64)
    pos = bracket_renewal_steps(cs_year, cs_month, cs_day, at, ones, td, find="last_lt") + 1
    out[multi] = np.clip(pos, 1, cm)
    return out


def _days_to_timestamps(days: np.ndarray) -> pd.DatetimeIndex:
    if len(days) == 0:
        return pd.DatetimeIndex([])
    ms = np.round(days * 86_400_000.0).astype(np.int64)
    return pd.to_datetime(ms, unit="ms")


def expand_person_period(
    design,
    *,
    base_period: str = "month",
    renewal_tolerance: float = 3.0,
) -> PersonPeriodTable:
    """Expand a compact ``StudyDesign`` into a renewal-aware person-period table (T-19).

    Args:
        design: A validated ``StudyDesign`` (single-spell or interval; with or without
            ``billing_cycle_col``).
        base_period: Tenure grid period -- ``"month"`` (default, calendar months from ``origin``),
            ``"week"``, or ``"day"``.
        renewal_tolerance: Non-negative tolerance in days around a scheduled renewal date ``r``
            for classifying a churn event as a renewal-boundary churn rather than an off-cycle
            churn (accounts for billing/retry processing lag). Default ``3.0`` days; pass ``0.0``
            for exact-date matching only.

    Returns:
        A :class:`PersonPeriodTable` whose ``.table`` carries both renewal-opportunity rows
        (``is_renewal_period == 1``) and off-cycle exposure rows (``is_renewal_period == 0``),
        preserving exact event counts and calendar exposure.
    """
    if base_period not in _BASE_PERIODS:
        raise TenureValidationError(
            f"Unsupported base_period {base_period!r}; choose from {list(_BASE_PERIODS)}."
        )
    tol_days = float(renewal_tolerance)
    if not np.isfinite(tol_days) or tol_days < 0.0:
        raise TenureValidationError(
            f"renewal_tolerance must be finite and >= 0; got {renewal_tolerance!r}."
        )

    table = design.canonical
    factor = unit_factor(design.time_unit)
    billing_cycle_col = getattr(design, "billing_cycle_col", None)
    cycle_anchor_col = getattr(design, "cycle_anchor_col", None)
    cycle_months_map = dict(getattr(design, "cycle_months", None) or {})
    covariate_cols = list(getattr(design, "covariate_cols", []) or [])
    group_cols = list(getattr(design, "group_cols", []) or [])

    extra = [c for c in (billing_cycle_col, cycle_anchor_col) if c is not None]
    carried_cols = list(dict.fromkeys([*covariate_cols, *group_cols, *extra]))
    cols = [*PERSON_PERIOD_CORE_COLUMNS, *carried_cols]

    n_rows = len(table)
    if n_rows == 0:
        return PersonPeriodTable(
            table=pd.DataFrame(columns=cols),
            base_period=base_period,
            renewal_tolerance=tol_days,
            billing_cycle_col=billing_cycle_col,
            cycle_anchor_col=cycle_anchor_col,
            cycle_months=cycle_months_map,
            carried_cols=carried_cols,
        )

    ids = table[ID].to_numpy()
    origins = pd.to_datetime(table[ORIGIN])
    entries = table[ENTRY].to_numpy(dtype=float)
    exits = table[EXIT].to_numpy(dtype=float)
    events = table[EVENT].to_numpy(dtype=np.int64)

    o_year, o_month, o_day, o_tod, o_days = decompose_timestamps(origins)
    # Match _reconstruct_date: 1ms rounding erases float64 round-off from time_unit conversions.
    s_days = np.round((o_days + entries * factor) * 86_400_000.0) / 86_400_000.0
    e_days = np.round((o_days + exits * factor) * 86_400_000.0) / 86_400_000.0

    # --- 1. Renewal classification & renewal-opportunity row arrays ----------------------------
    if billing_cycle_col is not None:
        c_months_arr = (
            table[billing_cycle_col].astype(str).map(cycle_months_map).to_numpy(dtype=np.int64)
        )
        anchors = pd.to_datetime(table[cycle_anchor_col])
        a_year, a_month, a_day, a_tod, _ = decompose_timestamps(anchors)

        k_ren_lo = bracket_renewal_steps(
            a_year, a_month, a_day, a_tod, c_months_arr, s_days, find="first_gt"
        )
        k_ren_hi = bracket_renewal_steps(
            a_year, a_month, a_day, a_tod, c_months_arr, e_days, find="last_le"
        )
        has_ren = k_ren_hi >= k_ren_lo

        # Classify terminal churns (ev == 1 and e_days > s_days) against nearest renewal within tol
        ev_pos = (events == 1) & (e_days > s_days)
        is_ren_churn = np.zeros(n_rows, dtype=bool)
        churn_r_days = np.full(n_rows, np.nan, dtype=np.float64)
        k_emit_hi = k_ren_hi.copy()

        if np.any(ev_pos):
            idx_ev = np.flatnonzero(ev_pos)
            ay_e, am_e, ad_e, at_e = a_year[idx_ev], a_month[idx_ev], a_day[idx_ev], a_tod[idx_ev]
            cm_e = c_months_arr[idx_ev]
            sd_e, ed_e = s_days[idx_ev], e_days[idx_ev]
            khi_e = k_ren_hi[idx_ev]
            has_e = has_ren[idx_ev]

            prev_r = add_calendar_months_days(ay_e, am_e, ad_e, at_e, khi_e * cm_e)
            next_r = add_calendar_months_days(ay_e, am_e, ad_e, at_e, (khi_e + 1) * cm_e)

            cand_prev = has_e & ((ed_e - prev_r) <= tol_days + 1e-11)
            cand_next = (next_r > sd_e) & ((next_r - ed_e) <= tol_days + 1e-11)
            use_prev = cand_prev & (~cand_next | ((ed_e - prev_r) <= (next_r - ed_e)))
            use_next = cand_next & ~use_prev
            matched = use_prev | use_next

            is_ren_churn[idx_ev] = matched
            churn_r_days[idx_ev] = np.where(use_prev, prev_r, np.where(use_next, next_r, np.nan))
            k_emit_hi[idx_ev] = np.where(use_next, khi_e + 1, khi_e)

        off_cycle_end = np.where(is_ren_churn, np.minimum(e_days, churn_r_days), e_days)
        off_cycle_ev = np.where(is_ren_churn, 0, events)

        ren_counts = np.maximum(0, k_emit_hi - k_ren_lo + 1)
        ren_src, ren_k = _segmented_arange(k_ren_lo, ren_counts)
        if len(ren_src) > 0:
            r_days = add_calendar_months_days(
                a_year[ren_src],
                a_month[ren_src],
                a_day[ren_src],
                a_tod[ren_src],
                ren_k * c_months_arr[ren_src],
            )
            ren_period = _period_index_vec(
                o_year[ren_src],
                o_month[ren_src],
                o_day[ren_src],
                o_tod[ren_src],
                o_days[ren_src],
                r_days,
                base_period,
            )
            ren_event = (is_ren_churn[ren_src] & (ren_k == k_emit_hi[ren_src])).astype(np.int64)
            ren_c_months = c_months_arr[ren_src]
        else:
            r_days = np.empty(0, dtype=np.float64)
            ren_period = np.empty(0, dtype=np.int64)
            ren_event = np.empty(0, dtype=np.int64)
            ren_c_months = np.empty(0, dtype=np.int64)
    else:
        c_months_arr = np.zeros(n_rows, dtype=np.int64)
        a_year = a_month = a_day = a_tod = None
        off_cycle_end = e_days
        off_cycle_ev = events
        ren_src = np.empty(0, dtype=np.int64)
        r_days = np.empty(0, dtype=np.float64)
        ren_period = np.empty(0, dtype=np.int64)
        ren_event = np.empty(0, dtype=np.int64)
        ren_c_months = np.empty(0, dtype=np.int64)

    # --- 2. Off-cycle exposure segments --------------------------------------------------------
    parts_src: list[np.ndarray] = []
    parts_per: list[np.ndarray] = []
    parts_lo: list[np.ndarray] = []
    parts_hi: list[np.ndarray] = []
    parts_ev: list[np.ndarray] = []
    parts_is_ren: list[np.ndarray] = []
    parts_is_off: list[np.ndarray] = []
    parts_exp: list[np.ndarray] = []
    parts_cm: list[np.ndarray] = []
    parts_cp: list[np.ndarray] = []

    # 2a. Same-day churns (seg_end == seg_start and off_cycle_ev == 1): exposure == 0.0
    same_day_idx = np.flatnonzero((off_cycle_end == s_days) & (off_cycle_ev == 1))
    if len(same_day_idx) > 0:
        sd_end = off_cycle_end[same_day_idx]
        sd_per = _period_index_vec(
            o_year[same_day_idx],
            o_month[same_day_idx],
            o_day[same_day_idx],
            o_tod[same_day_idx],
            o_days[same_day_idx],
            sd_end,
            base_period,
        )
        if billing_cycle_col is not None and a_year is not None:
            sd_cp = _cycle_position_vec(
                a_year[same_day_idx],
                a_month[same_day_idx],
                a_day[same_day_idx],
                a_tod[same_day_idx],
                c_months_arr[same_day_idx],
                sd_end,
            )
        else:
            sd_cp = np.zeros(len(same_day_idx), dtype=np.int64)
        parts_src.append(same_day_idx)
        parts_per.append(sd_per)
        parts_lo.append(s_days[same_day_idx])
        parts_hi.append(sd_end)
        parts_ev.append(np.ones(len(same_day_idx), dtype=np.int64))
        parts_is_ren.append(np.zeros(len(same_day_idx), dtype=np.int64))
        parts_is_off.append(np.ones(len(same_day_idx), dtype=bool))
        parts_exp.append(np.zeros(len(same_day_idx), dtype=np.float64))
        parts_cm.append(c_months_arr[same_day_idx])
        parts_cp.append(sd_cp)

    # 2b. Positive-length off-cycle segments (off_cycle_end > s_days)
    pos_idx = np.flatnonzero(off_cycle_end > s_days)
    if len(pos_idx) > 0:
        eps_us_days = 1.0 / 86_400_000_000.0
        k_start = _period_index_vec(
            o_year[pos_idx],
            o_month[pos_idx],
            o_day[pos_idx],
            o_tod[pos_idx],
            o_days[pos_idx],
            s_days[pos_idx] + eps_us_days,
            base_period,
        )
        k_end = _period_index_vec(
            o_year[pos_idx],
            o_month[pos_idx],
            o_day[pos_idx],
            o_tod[pos_idx],
            o_days[pos_idx],
            off_cycle_end[pos_idx],
            base_period,
        )
        seg_counts = np.maximum(0, k_end - k_start + 1)
        loc_src, seg_k = _segmented_arange(k_start, seg_counts)
        if len(loc_src) > 0:
            g_src = pos_idx[loc_src]
            b_lo = _period_boundary_days_vec(
                o_year[g_src],
                o_month[g_src],
                o_day[g_src],
                o_tod[g_src],
                o_days[g_src],
                seg_k - 1,
                base_period,
            )
            b_hi = _period_boundary_days_vec(
                o_year[g_src],
                o_month[g_src],
                o_day[g_src],
                o_tod[g_src],
                o_days[g_src],
                seg_k,
                base_period,
            )
            lo = np.maximum(s_days[g_src], b_lo)
            hi = np.minimum(off_cycle_end[g_src], b_hi)
            keep = hi > lo
            if not np.all(keep):
                g_src = g_src[keep]
                loc_src = loc_src[keep]
                seg_k = seg_k[keep]
                b_lo = b_lo[keep]
                b_hi = b_hi[keep]
                lo = lo[keep]
                hi = hi[keep]
            exposure = (hi - lo) / (b_hi - b_lo)
            is_last = seg_k == k_end[loc_src]
            seg_ev = np.where(is_last, off_cycle_ev[g_src], 0).astype(np.int64)
            if billing_cycle_col is not None and a_year is not None:
                seg_cp = _cycle_position_vec(
                    a_year[g_src],
                    a_month[g_src],
                    a_day[g_src],
                    a_tod[g_src],
                    c_months_arr[g_src],
                    hi,
                )
            else:
                seg_cp = np.zeros(len(g_src), dtype=np.int64)
            parts_src.append(g_src)
            parts_per.append(seg_k)
            parts_lo.append(lo)
            parts_hi.append(hi)
            parts_ev.append(seg_ev)
            parts_is_ren.append(np.zeros(len(g_src), dtype=np.int64))
            parts_is_off.append(seg_ev == 1)
            parts_exp.append(exposure)
            parts_cm.append(c_months_arr[g_src])
            parts_cp.append(seg_cp)

    # 2c. Renewal-opportunity rows (exposure == 1.0)
    if len(ren_src) > 0:
        parts_src.append(ren_src)
        parts_per.append(ren_period)
        parts_lo.append(r_days)
        parts_hi.append(r_days)
        parts_ev.append(ren_event)
        parts_is_ren.append(np.ones(len(ren_src), dtype=np.int64))
        parts_is_off.append(np.zeros(len(ren_src), dtype=bool))
        parts_exp.append(np.ones(len(ren_src), dtype=np.float64))
        parts_cm.append(ren_c_months)
        parts_cp.append(ren_c_months)

    if not parts_src:
        out_df = pd.DataFrame(columns=cols)
    else:
        all_src = np.concatenate(parts_src)
        data_dict: dict[str, object] = {
            "id": ids[all_src],
            "period": np.concatenate(parts_per),
            "period_start": _days_to_timestamps(np.concatenate(parts_lo)),
            "period_end": _days_to_timestamps(np.concatenate(parts_hi)),
            "event": np.concatenate(parts_ev),
            "is_renewal_period": np.concatenate(parts_is_ren),
            "is_off_cycle_event": np.concatenate(parts_is_off),
            "exposure": np.concatenate(parts_exp),
            "cycle_months": np.concatenate(parts_cm),
            "cycle_period": np.concatenate(parts_cp),
        }
        for col in carried_cols:
            data_dict[col] = table[col].to_numpy()[all_src]
        out_df = pd.DataFrame(data_dict, columns=cols)
        out_df = out_df.sort_values(
            ["id", "period", "is_renewal_period", "period_start"], kind="mergesort"
        ).reset_index(drop=True)

    return PersonPeriodTable(
        table=out_df,
        base_period=base_period,
        renewal_tolerance=tol_days,
        billing_cycle_col=billing_cycle_col,
        cycle_anchor_col=cycle_anchor_col,
        cycle_months=cycle_months_map,
        carried_cols=carried_cols,
    )


# --- Exact two-component discrete-time hazard & log-likelihood (DB-4) --------------------------


def row_hazard(
    eta: np.ndarray,
    exposure: np.ndarray,
    is_renewal: np.ndarray,
    *,
    link: str = "cloglog",
) -> np.ndarray:
    """Exact per-row event probability ``h_i in (0, 1)`` for both renewal and off-cycle rows.

    - Renewal rows (``is_renewal == 1``): point-in-time Bernoulli trial (``e_eff = 1.0``).
    - Off-cycle rows (``is_renewal == 0``): exposure ``e_i`` enters with exact splitting invariance:
      - ``"cloglog"``: ``1 - exp(-e_i * exp(eta_i))`` (exact ``log(e_i)`` offset).
      - ``"logit"``: ``1 - (1 + exp(eta_i)) ** (-e_i)`` (sub-period survival power law; equals
        ``sigmoid(eta_i)`` when ``e_i == 1``).
    """
    if link not in ("cloglog", "logit"):
        raise TenureValidationError(f"Unsupported link {link!r}; choose 'cloglog' or 'logit'.")
    eta = np.asarray(eta, dtype=float)
    exp_arr = np.asarray(exposure, dtype=float)
    ren = np.asarray(is_renewal, dtype=int) == 1
    e_eff = np.where(ren, 1.0, exp_arr)
    if (e_eff < 0.0).any():
        raise TenureValidationError("exposure must be >= 0.")

    if link == "cloglog":
        # -expm1(-e * exp(eta)), numerically stable for extreme eta.
        eta_c = np.clip(eta, -500.0, 50.0)
        rate = e_eff * np.exp(eta_c)
        return -np.expm1(-rate)

    # link == "logit": 1 - exp(-e * softplus(eta)) = -expm1(-e * log1p(exp(eta)))
    log1p_exp = np.logaddexp(0.0, eta)
    return -np.expm1(-e_eff * log1p_exp)


def discrete_log_likelihood(
    events: np.ndarray,
    eta: np.ndarray,
    exposure: np.ndarray,
    is_renewal: np.ndarray,
    *,
    link: str = "cloglog",
    zero_exposure_floor: float = 1.0 / 30.4375,
) -> float:
    """Exact two-component discrete-time log-likelihood (DB-4).

    Zero-exposure same-day churn rows (``event == 1`` and ``exposure == 0``) receive
    ``zero_exposure_floor`` (default 1 day of a month) so they contribute a finite likelihood term
    instead of ``-inf``; zero-exposure censored rows contribute ``0.0``.
    """
    y = np.asarray(events, dtype=float)
    eta = np.asarray(eta, dtype=float)
    exp_arr = np.asarray(exposure, dtype=float)
    ren = np.asarray(is_renewal, dtype=int) == 1
    e_eff = np.where(ren, 1.0, exp_arr)
    e_eff = np.where((y == 1.0) & (e_eff == 0.0), float(zero_exposure_floor), e_eff)

    if link == "cloglog":
        eta_c = np.clip(eta, -500.0, 50.0)
        rate = e_eff * np.exp(eta_c)
        # log(1 - h) = -rate; log(h) = log(-expm1(-rate))
        log_surv = -rate
        with np.errstate(divide="ignore"):
            log_h = np.log(-np.expm1(-rate))
    elif link == "logit":
        # log(1 - h) = -e * log1p(exp(eta)); log(h) = log(-expm1(-e * log1p(exp(eta))))
        a = e_eff * np.logaddexp(0.0, eta)
        log_surv = -a
        with np.errstate(divide="ignore"):
            log_h = np.log(-np.expm1(-a))
    else:
        raise TenureValidationError(f"Unsupported link {link!r}; choose 'cloglog' or 'logit'.")

    # Only rows with y == 1 read log_h; rows with y == 0 read log_surv (safe even when e_eff == 0).
    contrib = np.where(y == 1.0, log_h, log_surv)
    return float(np.sum(contrib))

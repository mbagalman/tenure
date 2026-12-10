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

from tenure._billing import add_calendar_months, next_renewal_after, renewal_dates_in_window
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
    tol = pd.to_timedelta(tol_days, unit="D")

    table = design.canonical
    factor = unit_factor(design.time_unit)
    billing_cycle_col = getattr(design, "billing_cycle_col", None)
    cycle_anchor_col = getattr(design, "cycle_anchor_col", None)
    cycle_months_map = dict(getattr(design, "cycle_months", None) or {})
    covariate_cols = list(getattr(design, "covariate_cols", []) or [])
    group_cols = list(getattr(design, "group_cols", []) or [])

    extra = [c for c in (billing_cycle_col, cycle_anchor_col) if c is not None]
    carried_cols = list(dict.fromkeys([*covariate_cols, *group_cols, *extra]))

    ids = table[ID].to_numpy()
    origins = pd.to_datetime(table[ORIGIN])
    entries = table[ENTRY].to_numpy(dtype=float)
    exits = table[EXIT].to_numpy(dtype=float)
    events = table[EVENT].to_numpy(dtype=int)

    rows_out: list[dict] = []
    for i in range(len(table)):
        cid = ids[i]
        origin = origins.iat[i]
        s_date = _reconstruct_date(origin, entries[i], factor)
        e_date = _reconstruct_date(origin, exits[i], factor)
        ev = int(events[i])
        carried_vals = {col: table[col].iat[i] for col in carried_cols}

        if billing_cycle_col is None:
            _emit_off_cycle_segments(
                rows_out,
                cid=cid,
                origin=origin,
                seg_start=s_date,
                seg_end=e_date,
                base_period=base_period,
                terminal_event=ev,
                anchor=None,
                c_months=0,
                carried_vals=carried_vals,
            )
            continue

        cyc_label = str(table[billing_cycle_col].iat[i])
        c_months = int(cycle_months_map[cyc_label])
        anchor = pd.Timestamp(table[cycle_anchor_col].iat[i])

        # Scheduled renewals observed in (s_date, e_date] per Canonical Renewal-Timestamp Rule.
        renewals = renewal_dates_in_window(
            anchor, c_months, s_date, e_date, include_start=False, include_end=True
        )

        churn_renewal: pd.Timestamp | None = None
        if ev == 1 and e_date > s_date:
            churn_renewal = _classify_renewal_churn(renewals, anchor, c_months, s_date, e_date, tol)

        # Build the full ordered list of renewal opportunities observed on this row.
        renewal_events: list[tuple[pd.Timestamp, int]] = []
        if churn_renewal is not None:
            for r in renewals:
                if r < churn_renewal:
                    renewal_events.append((r, 0))
            renewal_events.append((churn_renewal, 1))
            # If the churn happened slightly AFTER r (processing lag within tol), stop off-cycle
            # exposure at r so lag days are not counted as post-renewal survival.
            off_cycle_end = min(e_date, churn_renewal)
            off_cycle_ev = 0
        else:
            for r in renewals:
                renewal_events.append((r, 0))
            off_cycle_end = e_date
            off_cycle_ev = ev

        # Emit off-cycle exposure segments up to off_cycle_end.
        _emit_off_cycle_segments(
            rows_out,
            cid=cid,
            origin=origin,
            seg_start=s_date,
            seg_end=off_cycle_end,
            base_period=base_period,
            terminal_event=off_cycle_ev,
            anchor=anchor,
            c_months=c_months,
            carried_vals=carried_vals,
        )

        # Emit point-in-time renewal opportunity rows (exposure = 1.0).
        for r, r_ev in renewal_events:
            k = _period_index(origin, r, base_period)
            rows_out.append(
                {
                    "id": cid,
                    "period": k,
                    "period_start": r,
                    "period_end": r,
                    "event": r_ev,
                    "is_renewal_period": 1,
                    "is_off_cycle_event": False,
                    "exposure": 1.0,
                    "cycle_months": c_months,
                    "cycle_period": c_months,
                    **carried_vals,
                }
            )

    cols = [*PERSON_PERIOD_CORE_COLUMNS, *carried_cols]
    out_df = pd.DataFrame(rows_out, columns=cols) if rows_out else pd.DataFrame(columns=cols)
    if not out_df.empty:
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

"""Payment-schedule-tied upfront LTV engine (T-21; DB-5 & Canonical Renewal-Timestamp Rule).

Implements exact upfront cycle-start valuation for both cohort LTV (:func:`survival_weighted_ltv`)
and per-customer residual LTV (:func:`residual_ltv`):

- **Who earns a renewal payment at ``r``:** right-continuous ``S(r)`` (post-jump survival at ``r``,
  after the renewal-churn decision).
- **Snapshot boundary (``residual_ltv``):** scheduled payments at ``r <= active_as_of`` (i.e.
  ``r <= t0``) are already collected and excluded; only future payments with ``t0 < r < end``
  contribute.
- **Horizon boundary:** payments satisfy ``0 <= r < h_eff`` (cohort LTV) or ``t0 < r < end``
  (residual LTV), so a 1-year cohort horizon ``[0, 12m)`` counts 12 monthly payments
  (``0, 1, ..., 11``) and 1 annual payment (``0``).
- **Fractional discounting:** every payment at future offset ``u = r - t0`` is discounted by
  ``(1 + discount_rate) ** (-u / period_length)``.
- **Pooled heterogeneous-cadence guard (DB-5):** refuses silent upfront valuation on a pooled
  curve mixing heterogeneous billing cycles (``billing_cycle == "__mixed__"``) without explicit
  per-group schedules.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from tenure._billing import DEFAULT_CYCLE_MONTHS, renewal_dates_in_window
from tenure._frame import unit_factor
from tenure.estimators.survival import GroupCurve
from tenure.exceptions import TenureValidationError
from tenure.outputs._common import period_length_in_units

_BOUNDARY_EPS = 1e-9


def cycle_payment_amount(
    schedule: np.ndarray,
    start_t: float,
    cycle_len: float,
    period_len: float,
) -> float:
    """Upfront contribution margin collected for one billing cycle starting at ``start_t``.

    For a flat margin ``M``, equals ``M * (cycle_len / period_len)`` identically (e.g. an annual
    cycle with a monthly margin of $10 collects ``12 * $10 = $120`` upfront; an annual cycle with
    an annual margin of $120 collects ``1 * $120 = $120``). For a step margin schedule (e.g. intro
    pricing ``[5, 5, 5, 10]``), integrates the schedule over ``[start_t, start_t + cycle_len)``
    divided by ``period_len``.
    """
    if schedule.size == 1:
        return float(schedule[0]) * (cycle_len / period_len)
    a = max(float(start_t), 0.0)
    b = a + float(cycle_len)
    if b <= a:
        return 0.0
    cuts = [a, b]
    for m in range(1, schedule.size):
        pt = m * period_len
        if a < pt < b:
            cuts.append(pt)
    cuts.sort()
    total = 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        if hi <= lo:
            continue
        mid = 0.5 * (lo + hi)
        idx = min(int(math.floor(mid / period_len)), schedule.size - 1)
        total += float(schedule[idx]) * (hi - lo) / period_len
    return float(total)


def _nominal_payment_times(step: float, end: float, *, start: float = 0.0) -> np.ndarray:
    """Generate nominal upfront payment tenures ``k * step`` in ``[start, end)``."""
    if end <= _BOUNDARY_EPS or step <= 0.0:
        return np.empty(0, dtype=float)
    n = int(math.ceil(end / step)) + 1
    pts = np.arange(n, dtype=float) * step
    return pts[(pts >= start - _BOUNDARY_EPS) & (pts < end - _BOUNDARY_EPS)]


def _parse_group_schedule_spec(
    spec: Any,
    *,
    group: str,
    h_eff: float,
    period_len: float,
    time_unit: str,
) -> tuple[np.ndarray, float]:
    """Resolve an explicit user ``payment_schedule`` entry into ``(payment_times, cycle_len)``."""
    if isinstance(spec, str):
        norm = spec.strip().lower()
        if norm not in DEFAULT_CYCLE_MONTHS:
            raise TenureValidationError(
                f"Unknown cadence {spec!r} in payment_schedule for group {group!r}; "
                f"choose from {sorted(DEFAULT_CYCLE_MONTHS)} or pass explicit payment times."
            )
        c_len = DEFAULT_CYCLE_MONTHS[norm] * period_length_in_units("month", time_unit)
        return _nominal_payment_times(c_len, h_eff), c_len

    try:
        arr = np.atleast_1d(np.asarray(spec, dtype=float))
    except (TypeError, ValueError) as exc:
        raise TenureValidationError(
            f"Invalid payment_schedule for group {group!r}: expected a cadence name or "
            f"numeric sequence of payment times; got {spec!r}."
        ) from exc
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all() or (arr < 0.0).any():
        raise TenureValidationError(
            f"payment_schedule times for group {group!r} must be finite, non-negative numbers."
        )
    if arr.size > 1 and (np.diff(arr) <= 0.0).any():
        raise TenureValidationError(
            f"payment_schedule times for group {group!r} must be strictly ascending."
        )
    return arr[arr < h_eff - _BOUNDARY_EPS], period_len


def describe_cohort_schedule_source(survival, payment_schedule: Any = None) -> str:
    """Short provenance label for how upfront cohort payment dates were determined."""
    if payment_schedule is not None:
        return "explicit"
    has_cal = [survival.curve(g).payment_times is not None for g in survival.groups]
    if all(has_cal):
        return "calendar"
    if any(has_cal):
        return "mixed (calendar, nominal)"
    return "nominal"


def resolve_cohort_payment_schedule(
    curve: GroupCurve,
    *,
    group: str,
    h_eff: float,
    period_len: float,
    time_unit: str,
    payment_schedule: Any = None,
) -> tuple[np.ndarray, float]:
    """Resolve ``(payment_times_in_0_to_heff, cycle_len)`` for one group curve in cohort LTV."""
    if payment_schedule is not None:
        if isinstance(payment_schedule, Mapping):
            keyed = {str(k): v for k, v in payment_schedule.items()}
            if str(group) not in keyed:
                raise TenureValidationError(
                    f"payment_schedule is keyed by group but has no entry for {group!r} "
                    f"(got {sorted(keyed)})."
                )
            spec = keyed[str(group)]
        else:
            spec = payment_schedule
        return _parse_group_schedule_spec(
            spec,
            group=group,
            h_eff=h_eff,
            period_len=period_len,
            time_unit=time_unit,
        )

    if curve.billing_cycle == "__mixed__":
        raise TenureValidationError(
            f"Cannot compute upfront LTV on pooled group {group!r} containing heterogeneous "
            "billing cycles. Fit or predict separate curves per cadence (e.g. "
            "KaplanMeier().fit(design, by='billing_cycle') or DiscreteHazard.predict_survival()) "
            "and value each cadence profile before aggregating."
        )

    if curve.cycle_months is not None and curve.cycle_months > 0:
        cycle_len = curve.cycle_months * period_length_in_units("month", time_unit)
    else:
        cycle_len = period_len

    if curve.payment_times is not None:
        pts = np.asarray(curve.payment_times, dtype=float)
        # If the curve's stored payment_times only cover its observed grid and a parametric/hybrid
        # horizon reaches beyond, extend nominally at cycle_len from the last payment.
        if pts.size > 0 and pts[-1] + cycle_len < h_eff - _BOUNDARY_EPS:
            extra = []
            nxt = float(pts[-1]) + cycle_len
            while nxt < h_eff - _BOUNDARY_EPS:
                extra.append(nxt)
                nxt += cycle_len
            if extra:
                pts = np.concatenate([pts, np.asarray(extra, dtype=float)])
        pts = pts[(pts >= -_BOUNDARY_EPS) & (pts < h_eff - _BOUNDARY_EPS)]
        return pts, cycle_len

    return _nominal_payment_times(cycle_len, h_eff), cycle_len


def upfront_cohort_ltv(
    curve: GroupCurve,
    *,
    group: str,
    h_eff: float,
    schedule: np.ndarray,
    period_len: float,
    discount_rate: float,
    time_unit: str,
    payment_schedule: Any = None,
) -> float:
    """Exact upfront survival-weighted cohort LTV for a single group over ``[0, h_eff)``."""
    pay_times, cycle_len = resolve_cohort_payment_schedule(
        curve,
        group=group,
        h_eff=h_eff,
        period_len=period_len,
        time_unit=time_unit,
        payment_schedule=payment_schedule,
    )
    if h_eff <= 0.0 or pay_times.size == 0:
        return 0.0
    surv = curve.at(pay_times)[0]
    total = 0.0
    for r_t, s_r in zip(pay_times, surv, strict=True):
        amt = cycle_payment_amount(schedule, float(r_t), cycle_len, period_len)
        disc = (1.0 + discount_rate) ** (-float(r_t) / period_len)
        total += amt * float(s_r) * disc
    return float(total)


def customer_future_payments(
    *,
    origin: pd.Timestamp | None,
    anchor: pd.Timestamp | None,
    cycle_months: int | None,
    t0: float,
    end: float,
    period_len: float,
    time_unit: str,
) -> tuple[np.ndarray, float]:
    """Return ``(future_payment_tenures, cycle_len)`` strictly inside ``(t0, end)``.

    Enforces the Canonical Renewal-Timestamp Rule:
    - Payments at ``r <= t0`` (including ``r == active_as_of``) are already collected (excluded).
    - Payments at ``r >= end`` (horizon or support cap) are excluded.
    """
    if end <= t0 + _BOUNDARY_EPS:
        cycle_len = (
            cycle_months * period_length_in_units("month", time_unit)
            if (cycle_months is not None and cycle_months > 0)
            else period_len
        )
        return np.empty(0, dtype=float), cycle_len

    if cycle_months is not None and cycle_months > 0:
        cycle_len = cycle_months * period_length_in_units("month", time_unit)
        if origin is not None and anchor is not None:
            factor = unit_factor(time_unit)
            start_ts = (origin + pd.to_timedelta(float(t0) * factor, unit="D")).round("ms")
            end_ts = (origin + pd.to_timedelta(float(end) * factor, unit="D")).round("ms")
            # Strictly > start_ts and strictly < end_ts (Canonical Renewal-Timestamp Rule).
            r_dates = renewal_dates_in_window(
                anchor,
                cycle_months,
                start_ts,
                end_ts,
                include_start=False,
                include_end=False,
            )
            tenures = np.array(
                [(r - origin).total_seconds() / 86400.0 / factor for r in r_dates],
                dtype=float,
            )
            tenures = tenures[(tenures > t0 + _BOUNDARY_EPS) & (tenures < end - _BOUNDARY_EPS)]
            return tenures, cycle_len
        # Nominal fallback when calendar dates are unavailable
        k_start = int(math.floor((t0 + _BOUNDARY_EPS) / cycle_len)) + 1
        k_end = int(math.ceil((end - _BOUNDARY_EPS) / cycle_len))
        pts = np.arange(max(k_start, 1), max(k_end, 1), dtype=float) * cycle_len
        pts = pts[(pts > t0 + _BOUNDARY_EPS) & (pts < end - _BOUNDARY_EPS)]
        return pts, cycle_len

    # No billing_cycle_col: nominal payments every period_len at k * period_len in (t0, end).
    k_start = int(math.floor((t0 + _BOUNDARY_EPS) / period_len)) + 1
    k_end = int(math.ceil((end - _BOUNDARY_EPS) / period_len))
    pts = np.arange(max(k_start, 1), max(k_end, 1), dtype=float) * period_len
    pts = pts[(pts > t0 + _BOUNDARY_EPS) & (pts < end - _BOUNDARY_EPS)]
    return pts, period_len


def upfront_customer_value(
    surv_at_fn,
    *,
    s_now: float,
    t0: float,
    cap: float,
    requested: float,
    schedule: np.ndarray,
    margin_clock: str,
    period_len: float,
    discount_rate: float,
    origin: pd.Timestamp | None,
    anchor: pd.Timestamp | None,
    cycle_months: int | None,
    time_unit: str,
) -> tuple[float, float]:
    """Upfront residual LTV and effective horizon for a single current customer.

    Returns ``(np.nan, 0.0)`` when the customer is already past supported tenure (``eff <= 0`` or
    ``s_now <= 0``); returns ``(0.0, eff)`` when supported with no renewals in ``(t0, end)``.
    """
    end = min(float(t0) + float(requested), float(cap))
    eff = max(end - float(t0), 0.0)
    if eff <= _BOUNDARY_EPS or s_now <= 0.0:
        return float("nan"), 0.0

    pay_times, cycle_len = customer_future_payments(
        origin=origin,
        anchor=anchor,
        cycle_months=cycle_months,
        t0=float(t0),
        end=end,
        period_len=period_len,
        time_unit=time_unit,
    )
    if pay_times.size == 0:
        return 0.0, float(eff)

    s_at_r = np.asarray(surv_at_fn(pay_times), dtype=float)
    total = 0.0
    for r_t, s_r in zip(pay_times, s_at_r, strict=True):
        clock_t = float(r_t) if margin_clock == "tenure" else float(r_t - t0)
        amt = cycle_payment_amount(schedule, clock_t, cycle_len, period_len)
        disc = (1.0 + discount_rate) ** (-(float(r_t) - float(t0)) / period_len)
        total += amt * (float(s_r) / float(s_now)) * disc
    return float(total), float(eff)

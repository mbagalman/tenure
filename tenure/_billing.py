"""Billing-cycle metadata validation and calendar renewal-schedule arithmetic (T-18).

Implements the calendar-date renewal rules and Canonical Renewal-Timestamp Rule from
``docs/discrete-billing-plan.md``:

- Built-in canonical cadences (in calendar months): monthly (1), quarterly (3), semiannual (6),
  annual (12), extensible via an explicit ``cycle_lengths`` mapping of label -> positive integer
  calendar months.
- Real calendar-month arithmetic with month-end clamping (Jan 31 + 1m -> Feb 28/29; Jan 31 + 2m ->
  Mar 31; Feb 29 + 12m -> Feb 28; Feb 29 + 48m -> Feb 29), always stepping from the original
  anchor rather than chaining 1-month additions or relying on approximate 30.4375-day months.
- Explicit renewal anchor support (``cycle_anchor_col``) for delayed entrants or same-cadence
  re-anchors, with automatic cadence-switch anchor resets on interval designs when no explicit
  anchor column is given.
"""

from __future__ import annotations

import calendar
from collections.abc import Mapping

import numpy as np
import pandas as pd

from tenure.exceptions import TenureValidationError

DEFAULT_CYCLE_MONTHS: dict[str, int] = {
    "monthly": 1,
    "quarterly": 3,
    "semiannual": 6,
    "annual": 12,
}


def resolve_cycle_lengths(cycle_lengths: Mapping[str, int] | None = None) -> dict[str, int]:
    """Return a normalized (lowercased-key) mapping of cadence label -> positive integer months."""
    resolved = dict(DEFAULT_CYCLE_MONTHS)
    if cycle_lengths is None:
        return resolved
    if not isinstance(cycle_lengths, Mapping):
        raise TenureValidationError(
            f"cycle_lengths must be a mapping of label -> positive integer months; "
            f"got {type(cycle_lengths).__name__}."
        )
    for raw_key, months in cycle_lengths.items():
        if raw_key is None or str(raw_key).strip() == "":
            raise TenureValidationError("cycle_lengths keys must be non-empty strings.")
        if isinstance(months, bool) or not isinstance(months, int | np.integer) or int(months) < 1:
            raise TenureValidationError(
                f"cycle_lengths[{raw_key!r}] must be a positive integer number of calendar "
                f"months; got {months!r}."
            )
        resolved[str(raw_key).strip().lower()] = int(months)
    return resolved


def validate_billing_cycles(
    series: pd.Series, col: str, cycle_lengths: Mapping[str, int] | None = None
) -> dict[str, int]:
    """Validate ``billing_cycle_col`` values and map each observed raw label to calendar months.

    Preserves the caller's exact raw string labels in the canonical table (so ``group_cols`` /
    ``covariate_cols`` / ``period_margin`` mappings using the caller's casing keep working) while
    validating case-insensitively against ``DEFAULT_CYCLE_MONTHS`` + ``cycle_lengths``.
    """
    if series.isna().any():
        bad = int(series.isna().sum())
        raise TenureValidationError(
            f"{bad} row(s) have a null value in billing_cycle_col={col!r}; every row needs a "
            "valid billing cycle."
        )
    lookup = resolve_cycle_lengths(cycle_lengths)
    observed: dict[str, int] = {}
    unknown: list[str] = []
    for raw in pd.unique(series):
        label = str(raw)
        key = label.strip().lower()
        if key not in lookup:
            unknown.append(label)
        else:
            observed[label] = lookup[key]
    if unknown:
        raise TenureValidationError(
            f"Unknown billing cycle value(s) {sorted(unknown)} in {col!r}; known cycles: "
            f"{sorted(lookup)}. Pass cycle_lengths={{...}} to map custom labels to calendar months."
        )
    return observed


def resolve_cycle_anchors(
    data: pd.DataFrame,
    *,
    ids,
    origin: pd.Series,
    billing_cycle_col: str,
    cycle_anchor_col: str | None,
    interval: bool,
    interval_start: pd.Series | None = None,
) -> pd.Series:
    """Resolve the calendar renewal anchor timestamp for every row, in ``data``'s row order.

    Rules (DB-2 & DB-3):
    - If ``cycle_anchor_col`` is provided, parse it strictly (nulls raise) and use it directly.
      This supports delayed entrants whose anchor cannot be recovered from ``origin`` and
      same-cadence re-anchors (e.g. moving a monthly bill date from the 15th to the 1st).
    - Otherwise, for single-spell designs, the anchor is ``origin``.
    - Otherwise, for interval designs, each subject's chronological intervals start anchored at
      ``origin``; whenever ``billing_cycle`` changes between consecutive intervals, the anchor
      resets to the new interval's start date. Intervals that only change non-cadence covariates
      keep the previous anchor intact.
    """
    if cycle_anchor_col is not None:
        anchors = pd.to_datetime(data[cycle_anchor_col], errors="raise").reset_index(drop=True)
        if anchors.isna().any():
            bad = int(anchors.isna().sum())
            raise TenureValidationError(
                f"{bad} row(s) have a missing {cycle_anchor_col!r} date. An explicit renewal "
                "anchor column must be populated for every row; fill it (e.g. with the origin "
                "or interval-start date) or drop those rows."
            )
        return anchors

    origin_clean = pd.to_datetime(origin).reset_index(drop=True)
    if not interval:
        return origin_clean

    if interval_start is None:  # pragma: no cover -- defensive
        raise TenureValidationError("Interval anchor resolution requires interval_start dates.")

    start_clean = pd.to_datetime(interval_start).reset_index(drop=True)
    work = pd.DataFrame(
        {
            "_pos": np.arange(len(origin_clean)),
            "_id": np.asarray(ids),
            "_origin": origin_clean,
            "_start": start_clean,
            "_cycle": data[billing_cycle_col].astype(str).str.strip().str.lower().to_numpy(),
        }
    )
    ordered = work.sort_values(["_id", "_start"], kind="mergesort").reset_index(drop=True)

    resolved_ordered: list[pd.Timestamp] = []
    prev_id = None
    prev_cycle = None
    cur_anchor = None
    for i in range(len(ordered)):
        cid = ordered["_id"].iat[i]
        cyc = ordered["_cycle"].iat[i]
        if cid != prev_id:
            cur_anchor = ordered["_origin"].iat[i]
        elif cyc != prev_cycle:
            cur_anchor = ordered["_start"].iat[i]
        resolved_ordered.append(cur_anchor)
        prev_id = cid
        prev_cycle = cyc

    out: list[pd.Timestamp] = [pd.NaT] * len(ordered)
    for pos, ts in zip(ordered["_pos"].to_numpy(), resolved_ordered, strict=True):
        out[int(pos)] = ts
    return pd.Series(out)


def add_calendar_months(anchor: pd.Timestamp, months: int) -> pd.Timestamp:
    """Add ``months`` calendar months to ``anchor`` with month-end clamping.

    Always step from the original ``anchor`` (``k * cycle_months``) rather than chaining 1-month
    additions so Jan 31 + 1m -> Feb 28/29 and Jan 31 + 2m -> Mar 31 (never Mar 28). Leap day
    Feb 29 + 12m -> Feb 28 and Feb 29 + 48m -> Feb 29.
    """
    anchor = pd.Timestamp(anchor)
    total = (anchor.year * 12 + (anchor.month - 1)) + int(months)
    year, month0 = divmod(total, 12)
    month = month0 + 1
    day = min(anchor.day, calendar.monthrange(year, month)[1])
    return anchor.replace(year=year, month=month, day=day)


def _approx_step_index(anchor: pd.Timestamp, target: pd.Timestamp, cycle_months: int) -> int:
    """Approximate integer step ``k`` such that ``add_calendar_months(anchor, k*cycle_months)`` is
    near ``target`` (used only to bracket the exact calendar search without scanning from k=0)."""
    month_diff = (target.year - anchor.year) * 12 + (target.month - anchor.month)
    return month_diff // cycle_months


def renewal_dates_in_window(
    anchor: pd.Timestamp,
    cycle_months: int,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    *,
    include_start: bool = False,
    include_end: bool = True,
) -> list[pd.Timestamp]:
    """Scheduled calendar renewal timestamps ``anchor + k * cycle_months`` inside a window.

    Default ``(window_start, window_end]`` matches the Canonical Renewal-Timestamp Rule:
    ``entry < r <= exit``. Works whether ``anchor`` is before, inside, or after the window (e.g.
    an explicit ``next_renewal_date`` in the future).
    """
    if isinstance(cycle_months, bool) or not isinstance(cycle_months, int | np.integer):
        raise TenureValidationError("cycle_months must be a positive integer.")
    cycle_months = int(cycle_months)
    if cycle_months < 1:
        raise TenureValidationError("cycle_months must be >= 1.")

    anchor = pd.Timestamp(anchor)
    window_start = pd.Timestamp(window_start)
    window_end = pd.Timestamp(window_end)
    if window_end < window_start or (
        window_end == window_start and not (include_start and include_end)
    ):
        return []

    k = _approx_step_index(anchor, window_start, cycle_months) - 1
    # Step backward if needed so the first candidate is strictly below window_start.
    while add_calendar_months(anchor, k * cycle_months) >= window_start:
        k -= 1

    dates: list[pd.Timestamp] = []
    while True:
        k += 1
        r = add_calendar_months(anchor, k * cycle_months)
        if r > window_end or (r == window_end and not include_end):
            break
        if r > window_start or (r == window_start and include_start):
            dates.append(r)
    return dates


def next_renewal_after(
    anchor: pd.Timestamp, cycle_months: int, as_of: pd.Timestamp
) -> pd.Timestamp:
    """First scheduled calendar renewal timestamp strictly after ``as_of`` (``r > as_of``)."""
    if isinstance(cycle_months, bool) or not isinstance(cycle_months, int | np.integer):
        raise TenureValidationError("cycle_months must be a positive integer.")
    cycle_months = int(cycle_months)
    if cycle_months < 1:
        raise TenureValidationError("cycle_months must be >= 1.")

    anchor = pd.Timestamp(anchor)
    as_of = pd.Timestamp(as_of)
    k = _approx_step_index(anchor, as_of, cycle_months)
    while add_calendar_months(anchor, k * cycle_months) > as_of:
        k -= 1
    while True:
        k += 1
        r = add_calendar_months(anchor, k * cycle_months)
        if r > as_of:
            return r


# ---------------------------------------------------------------------------
# Vectorized Gregorian calendar arithmetic (exact parity with add_calendar_months)
# ---------------------------------------------------------------------------

_DAYS_IN_MONTH = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64)


def civil_to_epoch_days(year: np.ndarray, month: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Exact Gregorian civil date ``(year, month, day)`` -> integer days since 1970-01-01."""
    y = np.asarray(year, dtype=np.int64) - (np.asarray(month, dtype=np.int64) <= 2)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    m = np.asarray(month, dtype=np.int64)
    mp = m + np.where(m > 2, -3, 9)
    doy = (153 * mp + 2) // 5 + np.asarray(day, dtype=np.int64) - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def decompose_timestamps(
    series: pd.Series | pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(year, month, day, tod_days, epoch_days)`` arrays for a datetime sequence."""
    dt = pd.DatetimeIndex(series)
    year = dt.year.to_numpy(dtype=np.int64)
    month = dt.month.to_numpy(dtype=np.int64)
    day = dt.day.to_numpy(dtype=np.int64)
    tod_days = (
        dt.hour.to_numpy(dtype=np.float64) * 3600.0
        + dt.minute.to_numpy(dtype=np.float64) * 60.0
        + dt.second.to_numpy(dtype=np.float64)
        + dt.microsecond.to_numpy(dtype=np.float64) * 1e-6
    ) / 86400.0
    epoch_days = civil_to_epoch_days(year, month, day).astype(np.float64) + tod_days
    return year, month, day, tod_days, epoch_days


def add_calendar_months_days(
    a_year: np.ndarray,
    a_month: np.ndarray,
    a_day: np.ndarray,
    a_tod: np.ndarray,
    delta_months: np.ndarray | int,
) -> np.ndarray:
    """Vectorized float64 epoch-days for ``add_calendar_months(anchor, delta_months)``."""
    total = (a_year * 12 + (a_month - 1)) + np.asarray(delta_months, dtype=np.int64)
    new_year, m0 = np.divmod(total, 12)
    new_month = m0 + 1
    is_leap = ((new_year % 4 == 0) & (new_year % 100 != 0)) | (new_year % 400 == 0)
    max_day = _DAYS_IN_MONTH[new_month] + ((new_month == 2) & is_leap)
    new_day = np.minimum(a_day, max_day)
    return civil_to_epoch_days(new_year, new_month, new_day).astype(np.float64) + a_tod


def bracket_renewal_steps(
    a_year: np.ndarray,
    a_month: np.ndarray,
    a_day: np.ndarray,
    a_tod: np.ndarray,
    c_months: np.ndarray,
    target_days: np.ndarray,
    *,
    find: str,
) -> np.ndarray:
    """Vectorized exact renewal step index ``k`` for ``r(k) = anchor + k * c_months``.

    ``find``:
    - ``"first_gt"``: smallest integer ``k`` with ``r(k) > target_days``
    - ``"last_le"``:  largest integer ``k`` with ``r(k) <= target_days``
    - ``"last_lt"``:  largest integer ``k`` with ``r(k) < target_days``
    """
    a_days = civil_to_epoch_days(a_year, a_month, a_day).astype(np.float64) + a_tod
    approx_months = np.floor((target_days - a_days) / 30.4375).astype(np.int64)
    k = np.floor_divide(approx_months, c_months)

    if find == "first_gt":
        r = add_calendar_months_days(a_year, a_month, a_day, a_tod, k * c_months)
        while True:
            too_high = r > target_days
            if not np.any(too_high):
                break
            k = np.where(too_high, k - 1, k)
            r = add_calendar_months_days(a_year, a_month, a_day, a_tod, k * c_months)
        while True:
            need_inc = r <= target_days
            if not np.any(need_inc):
                break
            k = np.where(need_inc, k + 1, k)
            r = add_calendar_months_days(a_year, a_month, a_day, a_tod, k * c_months)
        return k

    if find == "last_le":
        return (
            bracket_renewal_steps(
                a_year, a_month, a_day, a_tod, c_months, target_days, find="first_gt"
            )
            - 1
        )

    if find == "last_lt":
        r = add_calendar_months_days(a_year, a_month, a_day, a_tod, k * c_months)
        while True:
            too_high = r >= target_days
            if not np.any(too_high):
                break
            k = np.where(too_high, k - 1, k)
            r = add_calendar_months_days(a_year, a_month, a_day, a_tod, k * c_months)
        while True:
            r_next = add_calendar_months_days(a_year, a_month, a_day, a_tod, (k + 1) * c_months)
            can_inc = r_next < target_days
            if not np.any(can_inc):
                break
            k = np.where(can_inc, k + 1, k)
        return k

    raise ValueError(f"Unknown find mode: {find!r}")

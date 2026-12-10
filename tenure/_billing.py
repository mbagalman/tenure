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

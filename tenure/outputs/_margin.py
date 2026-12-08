"""Margin specifications for the LTV outputs (T-02): flat, scheduled, per group, per customer.

``period_margin`` accepts:

- a number -- the same margin every period (the original form);
- a sequence of numbers -- a schedule by period: element ``m`` is the margin in period ``m``, and
  the last value continues for every later period (intro pricing: ``[4.99] * 3 + [11.99]``);
- a mapping ``{group label: number or sequence}`` -- one margin (or schedule) per curve group
  (plan prices); every group must be covered;
- ``residual_ltv`` only: a ``pandas.Series`` indexed by customer id -- each customer's own margin
  (e.g. what they pay today). It must cover every customer being valued.

Which clock a schedule's periods count on is the caller's business (tenure since signup, or
periods from today); this module only parses and lays the values out.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from tenure.exceptions import TenureValidationError


def _as_schedule(value, where: str) -> np.ndarray:
    """One margin or a schedule of margins, as a non-empty 1-D float array of finite values."""
    if isinstance(value, str | bytes):
        raise TenureValidationError(
            f"{where} must be a number or a sequence of numbers; got {value!r}."
        )
    try:
        schedule = np.atleast_1d(np.asarray(value, dtype=float))
    except (TypeError, ValueError) as exc:
        raise TenureValidationError(
            f"{where} must be a number or a sequence of numbers; got {value!r}."
        ) from exc
    if schedule.ndim != 1 or schedule.size == 0:
        raise TenureValidationError(f"{where} must be a number or a non-empty flat sequence.")
    if not np.isfinite(schedule).all():
        raise TenureValidationError(f"{where} must contain only finite numbers; got {value!r}.")
    return schedule


def _by_group(period_margin: Mapping, groups) -> dict[str, np.ndarray]:
    keyed = {str(key): value for key, value in period_margin.items()}
    missing = sorted({str(g) for g in groups} - set(keyed))
    if missing:
        raise TenureValidationError(
            f"period_margin is keyed by group but has no entry for {missing} "
            f"(it has {sorted(keyed)}). Give every curve group a margin."
        )
    return {str(g): _as_schedule(keyed[str(g)], f"period_margin[{g!r}]") for g in set(groups)}


def schedules_by_group(period_margin, groups: list[str]) -> dict[str, np.ndarray]:
    """One schedule per curve group (cohort LTV)."""
    if isinstance(period_margin, pd.Series):
        raise TenureValidationError(
            "A per-customer period_margin (a Series indexed by customer id) only applies to "
            "residual_ltv. For cohort LTV, pass a number, a schedule, or a mapping by group."
        )
    if isinstance(period_margin, Mapping):
        return _by_group(period_margin, groups)
    schedule = _as_schedule(period_margin, "period_margin")
    return {group: schedule for group in groups}


def schedule_matrix(period_margin, *, groups, ids) -> np.ndarray:
    """One schedule per customer, padded to a common length by repeating each last value.

    ``groups`` is each customer's curve label, or ``None`` when the model has no groups (Cox).
    """
    n = len(ids)
    if isinstance(period_margin, pd.Series):
        if not period_margin.index.is_unique:
            raise TenureValidationError(
                "A per-customer period_margin Series must have one entry per customer id "
                "(its index has duplicates)."
            )
        values = period_margin.reindex(pd.Index(ids))
        missing = pd.Index(ids)[values.isna().to_numpy()]
        if len(missing):
            raise TenureValidationError(
                f"period_margin has no margin for {len(missing)} customer(s) being valued "
                f"(e.g. {list(missing[:5])}). Cover every current customer."
            )
        return _as_schedule(values.to_numpy(), "period_margin").reshape(n, 1)
    if isinstance(period_margin, Mapping):
        if groups is None:
            raise TenureValidationError(
                "period_margin is keyed by group, but this model gives each customer their own "
                "curve (no groups). Pass a Series indexed by customer id instead, e.g. "
                "df.set_index('customer_id')['plan'].map({'basic': 7.99, 'premium': 15.99})."
            )
        by_group = _by_group(period_margin, groups)
        rows = [by_group[str(g)] for g in groups]
    else:
        rows = [_as_schedule(period_margin, "period_margin")] * n
    width = max(len(r) for r in rows)
    return np.array([np.concatenate([r, np.repeat(r[-1], width - len(r))]) for r in rows])


def describe(period_margin):
    """Metadata form: the number itself when flat, else a short description."""
    if isinstance(period_margin, pd.Series):
        return "per customer"
    if isinstance(period_margin, Mapping):
        return "by group"
    schedule = _as_schedule(period_margin, "period_margin")
    if schedule.size == 1:
        return float(schedule[0])
    return f"schedule ({schedule.size} periods, then {schedule[-1]:g})"

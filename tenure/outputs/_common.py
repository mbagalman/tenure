"""Shared helpers for the business-output layer."""

from __future__ import annotations

import math

from tenure.estimators.survival import SurvivalFunction
from tenure.exceptions import TenureValidationError

DEFAULT_HORIZONS = (30, 60, 90, 180, 365)
DEFAULT_MIN_AT_RISK = 10

# Period length in days, used to reconcile a margin's period with the curve's time unit.
PERIOD_DAYS = {
    "day": 1.0,
    "week": 7.0,
    "month": 30.4375,
    "quarter": 3.0 * 30.4375,
    "semiannual": 6.0 * 30.4375,
    "year": 12.0 * 30.4375,
}
UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.4375}
BILLING_TIMINGS = ("prorated", "upfront")


def as_survival(estimator) -> SurvivalFunction:
    """Accept a SurvivalFunction or any fitted estimator exposing ``.survival_``."""
    if isinstance(estimator, SurvivalFunction):
        return estimator
    survival = getattr(estimator, "survival_", None)
    if isinstance(survival, SurvivalFunction):
        return survival
    raise TypeError(
        "Expected a SurvivalFunction or a fitted estimator exposing .survival_, "
        f"got {type(estimator).__name__}."
    )


def validate_horizon(horizon, name: str = "horizon") -> float:
    """``horizon`` as a float; raise unless finite and > 0 (a NaN would read the curve's end)."""
    value = float(horizon)
    if not math.isfinite(value) or value <= 0.0:
        raise TenureValidationError(f"{name} must be finite and > 0; got {horizon!r}.")
    return value


def validate_discount_rate(discount_rate) -> float:
    """``discount_rate`` as a float; raise unless finite and > -1 (-1 divides by 0)."""
    value = float(discount_rate)
    if not math.isfinite(value) or value <= -1.0:
        raise TenureValidationError(
            f"discount_rate must be finite and > -1; got {discount_rate!r}."
        )
    return value


def validate_billing_timing(billing_timing: str) -> str:
    """Validate ``billing_timing`` in ``('prorated', 'upfront')``."""
    if billing_timing not in BILLING_TIMINGS:
        raise TenureValidationError(
            f"Unsupported billing_timing {billing_timing!r}; choose from {list(BILLING_TIMINGS)}."
        )
    return billing_timing


def audit_verdict(report) -> str:
    """A short provenance string for an audit report (or 'not attached' when None)."""
    if report is None:
        return "not attached"
    if report.clean:
        verdict = "clean (no findings)"
    else:
        verdict = f"{len(report.blocks)} block(s), {len(report.warnings)} warning(s)"
    open_checks = [r.check_id for r in getattr(report, "not_evaluated", [])]
    if open_checks:
        verdict += f"; not evaluated: {', '.join(open_checks)}"
    return verdict


def period_length_in_units(period: str, time_unit: str) -> float:
    """Length of one ``period`` expressed in the curve's ``time_unit``."""
    try:
        return PERIOD_DAYS[period] / UNIT_DAYS[time_unit]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported period/time_unit ({period!r}/{time_unit!r}); "
            f"choose from {sorted(PERIOD_DAYS)}."
        ) from exc

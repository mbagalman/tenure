"""Per-customer residual LTV: what each CURRENT customer is worth from here on (T-01).

Cohort LTV (``survival_weighted_ltv``) answers "what is a new signup worth": it integrates the
survival curve from tenure 0. A customer who is still subscribed at tenure ``t0`` is a different
question. They have already survived the early churn, so their future follows the CONDITIONAL
survival ``S(t0 + u) / S(t0)``, not the cohort curve. Residual LTV over a forward window ``H`` is

    (M / L) * sum_m (1 + d)^(-m) * integral_{t0 + m L}^{t0 + (m+1) L} S(t) dt / S(t0)

with periods ``m`` counted from now (so discounting starts today). At ``t0 = 0`` this is exactly
the cohort LTV.

The same horizon-support honesty as cohort LTV applies (TNR005), and it matters MORE here: your
longest-tenured customers sit at the edge of the data, where an empirical curve has no support.
A window that runs past the model's support is truncated and flagged; a customer already beyond
it gets ``NaN``, never a fabricated number. A parametric or hybrid curve supports any horizon, so
it values those customers by explicit projection.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec

from tenure._frame import EVENT, EXIT, ID, ORIGIN, to_tenure
from tenure.audit.checks.tnr005_horizon_support import CHECK_ID as TNR005
from tenure.estimators.cox import CoxPH, predict_survival_aligned
from tenure.estimators.discrete_hazard import DiscreteHazard
from tenure.estimators.hybrid import HybridGroupCurve
from tenure.estimators.kaplan_meier import _group_labels
from tenure.estimators.parametric import ParametricGroupCurve
from tenure.estimators.survival import GroupCurve
from tenure.estimators.time_varying_cox import TimeVaryingCox
from tenure.exceptions import TenureValidationError
from tenure.outputs._common import (
    DEFAULT_MIN_AT_RISK,
    as_survival,
    audit_verdict,
    period_length_in_units,
    validate_billing_timing,
    validate_discount_rate,
    validate_horizon,
)
from tenure.outputs._margin import describe as describe_margin
from tenure.outputs._margin import schedule_matrix
from tenure.outputs._upfront import upfront_customer_value

_RESIDUAL_COLUMNS = [
    "id",
    "group",
    "current_tenure",
    "requested_horizon",
    "effective_horizon",
    "residual_ltv",
    "period",
    "truncated",
]

# Customers scored per lifelines predict_survival_function call (bounds the (times x customers)
# survival matrix held in memory for a CoxPH model).
_COX_CHUNK = 2000


@dataclass
class ResidualLTV:
    """Per-customer residual LTV (`.table`) plus provenance and support counts (`.metadata`)."""

    table: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    def to_csv(self, path=None) -> str:
        """CSV of ``.table`` with the metadata as leading ``# key: value`` comment lines."""
        header = "".join(f"# {key}: {value}\n" for key, value in self.metadata.items())
        csv = header + self.table.to_csv(index=False)
        if path is not None:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(csv)
        return csv

    def __repr__(self) -> str:
        return (
            f"ResidualLTV(n={len(self.table)}, horizon={self.metadata.get('horizon')}, "
            f"n_truncated={self.metadata.get('n_truncated')}, "
            f"audit_verdict={self.metadata.get('audit_verdict')!r})"
        )


def residual_ltv(
    model: Any,
    design: Any = None,
    *,
    period_margin: float | Sequence[float] | Mapping[str, Any] | pd.Series,
    horizon: float,
    discount_rate: float = 0.0,
    period: str = "month",
    by: str | list[str] | None = None,
    min_at_risk: int = DEFAULT_MIN_AT_RISK,
    audit_report: Any = None,
    margin_clock: str = "tenure",
    billing_timing: str = "prorated",
) -> ResidualLTV:
    """Remaining value of each current customer over the next ``horizon``, from where they are now.

    A customer at tenure ``t0`` has already survived the early churn, so their future is the
    conditional survival ``S(t0 + u) / S(t0)`` -- the cohort curve would undervalue a loyal
    customer and overvalue a brand-new one. Each customer's value is the period-correct,
    survival-weighted margin over the window ``[t0, t0 + horizon]``, discounted from today. For a
    customer at ``t0 = 0`` it equals :func:`survival_weighted_ltv`.

    Who is scored: customers still active at the design's snapshot (``active_as_of``). Churned
    customers, and non-churn exits censored before the snapshot (e.g. a migration mapped to
    ``censored``), are not current customers and are left out (counted in metadata). For an
    interval design, a customer's terminal interval without a churn event marks them current.

    Which curve: a ``CoxPH`` (including stratified) gives every customer their own curve from
    their covariates. A grouped estimator (``KaplanMeier``, ``ParametricSurvival``, a hybrid, or a
    ``SurvivalFunction``) gives each customer their group's curve, matched through ``by`` (the
    same column(s) the estimator was fit with).

    Support (TNR005): an empirical curve says nothing past its last event / adequate risk set.
    A window that runs past that point is truncated there and flagged ``truncated=True`` with the
    shorter ``effective_horizon``; a customer whose current tenure is already past it gets
    ``residual_ltv = NaN`` (``effective_horizon = 0``). Both emit a TNR005 warning, because
    values over different windows are not comparable -- truncation alone makes older customers
    look less valuable. ``ParametricSurvival`` or ``hybrid_survival(km, parametric)`` project the
    tail explicitly and support any horizon.

    Args:
        model: A fitted ``CoxPH``, or a grouped estimator / ``SurvivalFunction``.
        design: The ``StudyDesign`` holding the customers to value. Defaults to the Cox model's
            training design; required for grouped estimators (they do not keep their design).
        period_margin: Contribution margin earned per ``period`` a customer stays, in currency.
            A number applies to every period. A sequence is a schedule: element ``m`` is the
            margin in period ``m`` and the last value continues; ``margin_clock`` says what the
            periods count. A mapping gives each curve group its own number or schedule (plan
            prices) and must cover every group. A ``pandas.Series`` indexed by customer id gives
            each customer their own margin -- e.g. what they pay today -- and is how plan prices
            work with a Cox model, which has no groups:
            ``df.set_index("customer_id")["plan"].map({"basic": 7.99, "premium": 15.99})``.
        horizon: Forward window from today, in the design's ``time_unit`` (e.g. 365 days).
        discount_rate: Per-period discount rate; period ``m`` from today is discounted by
            ``(1 + discount_rate) ** (-m)``. Default ``0.0``.
        period: The margin's period -- ``"day"``, ``"week"``, ``"month"``, ``"quarter"``,
            ``"semiannual"``, or ``"year"`` -- reconciled against the time unit (FR-BO-3).
        by: Grouping column(s) mapping each customer to a curve of a grouped estimator. Not
            needed for a single-curve estimator, a Cox model, or a ``DiscreteHazard`` model.
        min_at_risk: Minimum at-risk count for a tenure to count as supported.
        audit_report: The design's ``AuditReport``, recorded as provenance in metadata.
        margin_clock: What a schedule's periods count. ``"tenure"`` (default): periods since
            each customer's signup, for tenure-based pricing such as an intro offer --
            ``[4.99] * 3 + [11.99]`` charges a customer now in month 2 one more intro month.
            ``"forward"``: periods from today, for a planned price change --
            ``[11.99] * 6 + [13.99]`` is a rise in six months for everyone. The survival curve
            does not know about prices, so a price change's own effect on churn is not included.
        billing_timing: ``"prorated"`` (default, continuous accrual / pro-rated refunds) or
            ``"upfront"`` (non-refundable cycle-start payments tied to each customer's actual
            renewal schedule; payments at ``r <= active_as_of`` are already collected and
            excluded, future payments satisfy ``active_as_of < r < min(t0 + horizon, cap)``,
            earned by post-jump ``S(r) / S(t0)`` and discounted fractionally from today).

    Returns:
        A :class:`ResidualLTV`. ``.table`` has one row per current customer: ``id``, ``group``
        (the curve used; ``None`` for a Cox model), ``current_tenure``, ``requested_horizon``,
        ``effective_horizon``, ``residual_ltv``, ``period``, ``truncated``. ``.metadata`` records
        the inputs, the counts of current / not-current / truncated / unsupported customers,
        ``total_residual_ltv`` (the sum over customers with a value -- it EXCLUDES ``NaN`` rows),
        and the audit verdict.
    """
    requested = _validate_inputs(horizon, discount_rate, margin_clock)
    billing_timing = validate_billing_timing(billing_timing)
    if isinstance(model, TimeVaryingCox):
        raise TenureValidationError(
            "residual_ltv does not support TimeVaryingCox: a customer's future value depends on "
            "their future covariate path, which is not observed. Use landmark(design, L) + CoxPH "
            "to value customers on their covariates as of today, or "
            "TimeVaryingCox.predict_survival(path) for an explicit hypothetical path."
        )
    is_cox = isinstance(model, CoxPH)
    is_discrete = isinstance(model, DiscreteHazard)
    if is_cox or is_discrete:
        model._require_fitted()  # a clear "fit first" error, before any fitted state is read
    if design is None:
        if not (is_cox or is_discrete):
            raise TenureValidationError(
                "residual_ltv needs the design holding the customers to value; grouped "
                "estimators do not keep it. Pass residual_ltv(estimator, design, ...)."
            )
        design = model.design
    if (is_cox or is_discrete) and model.design.time_unit != design.time_unit:
        raise TenureValidationError(
            f"time_unit mismatch: the model was fitted in {model.design.time_unit!r} but the "
            f"design's tenures are in {design.time_unit!r}. Fit and value on the same clock."
        )

    table = design.derive()
    current = _current_mask(design, table)
    n_subjects = int(table[ID].nunique())
    if not current.any():
        raise TenureValidationError(
            "No current customers to value: every subject in the design has churned or exited "
            "before the snapshot."
        )
    rows = table.loc[current]
    t0 = rows[EXIT].to_numpy(dtype=float)
    ids = rows[ID].to_numpy()
    billing_info = _customer_billing_info(design, rows)

    if is_cox:
        time_unit = design.time_unit
        groups = np.full(len(t0), None, dtype=object)
        margins = schedule_matrix(period_margin, groups=None, ids=ids)
        terms = _terms(requested, period, time_unit, discount_rate, margin_clock, billing_timing)
        value, eff = _cox_values(
            model,
            design,
            np.flatnonzero(current),
            t0,
            margins,
            terms,
            min_at_risk,
            billing_info,
        )
    elif is_discrete:
        time_unit = design.time_unit
        cyc_col = getattr(design, "billing_cycle_col", None)
        if cyc_col is not None and cyc_col in rows.columns:
            groups = rows[cyc_col].astype(str).to_numpy(dtype=object)
            margins = schedule_matrix(period_margin, groups=groups, ids=ids)
        else:
            groups = np.full(len(t0), None, dtype=object)
            margins = schedule_matrix(period_margin, groups=None, ids=ids)
        terms = _terms(requested, period, time_unit, discount_rate, margin_clock, billing_timing)
        value, eff = _discrete_values(model, rows, t0, margins, terms, min_at_risk, billing_info)
    else:
        survival = as_survival(model)
        time_unit = survival.time_unit
        if time_unit != design.time_unit:
            raise TenureValidationError(
                f"time_unit mismatch: the curves are in {time_unit!r} but the design's tenures "
                f"are in {design.time_unit!r}. Fit and value on the same clock."
            )
        groups = _assign_groups(survival, rows, by)
        if billing_timing == "upfront":
            _guard_pooled_mixed_cadences(survival, groups, design, rows)
        margins = schedule_matrix(period_margin, groups=groups, ids=ids)
        terms = _terms(requested, period, time_unit, discount_rate, margin_clock, billing_timing)
        value, eff = _grouped_values(
            survival, groups, t0, margins, terms, min_at_risk, billing_info
        )

    truncated = eff < requested - 1e-9
    unsupported = np.isnan(value)
    out = pd.DataFrame(
        {
            "id": ids,
            "group": groups,
            "current_tenure": t0,
            "requested_horizon": requested,
            "effective_horizon": eff,
            "residual_ltv": value,
            "period": period,
            "truncated": truncated,
        }
    )[_RESIDUAL_COLUMNS]

    n_truncated = int(truncated.sum())
    n_unsupported = int(unsupported.sum())
    if n_truncated:
        _warn_support(n_truncated, n_unsupported, len(out), requested, time_unit)

    metadata = {
        "horizon": requested,
        "time_unit": time_unit,
        "period": period,
        "billing_timing": billing_timing,
        **(
            {
                "payment_schedule_source": (
                    "calendar"
                    if getattr(design, "billing_cycle_col", None) is not None
                    else "nominal"
                )
            }
            if billing_timing == "upfront"
            else {}
        ),
        "period_margin": describe_margin(period_margin),
        "margin_clock": margin_clock,
        "discount_rate": float(discount_rate),
        "model": type(model).__name__,
        "as_of": None if design.active_as_of is None else str(design.active_as_of.date()),
        "n_customers": int(len(out)),
        "n_not_current": n_subjects - int(len(out)),
        "n_truncated": n_truncated,
        "n_unsupported": n_unsupported,
        "total_residual_ltv": float(np.nansum(value)),
        "min_at_risk": int(min_at_risk),
        "audit_verdict": audit_verdict(audit_report),
    }
    return ResidualLTV(table=out, metadata=metadata)


def _terms(
    requested, period, time_unit, discount_rate, margin_clock, billing_timing="prorated"
) -> _Terms:
    return _Terms(
        requested=requested,
        length=period_length_in_units(period, time_unit),
        discount=float(discount_rate),
        clock=margin_clock,
        billing_timing=billing_timing,
        time_unit=time_unit,
    )


def _validate_inputs(horizon, discount_rate, margin_clock) -> float:
    requested = validate_horizon(horizon)
    if margin_clock not in ("tenure", "forward"):
        raise TenureValidationError(
            f"margin_clock must be 'tenure' or 'forward'; got {margin_clock!r}."
        )
    validate_discount_rate(discount_rate)
    return requested


def _warn_support(n_truncated, n_unsupported, n, requested, time_unit) -> None:
    beyond = (
        f"; {n_unsupported} are already past the supported tenure, so their value is NaN"
        if n_unsupported
        else ""
    )
    warnings.warn(
        f"{TNR005}: for {n_truncated} of {n} customers the {requested:g}-{time_unit} window runs "
        f"past the curve's supported tenure, so their value covers a shorter window "
        f"(truncated=True, see effective_horizon){beyond}. Values over different windows are not "
        "comparable -- truncation alone makes longer-tenured customers look less valuable. To "
        "value them over the full window, project the tail explicitly with ParametricSurvival or "
        "hybrid_survival(km, parametric).",
        UserWarning,
        stacklevel=3,
    )


def _current_mask(design, table: pd.DataFrame) -> np.ndarray:
    """Rows describing a customer still subscribed at the snapshot (one row per customer)."""
    not_churned = table[EVENT].to_numpy() == 0
    if design.interval:
        # A subject's terminal interval (intervals are contiguous, so the max stop is unique).
        terminal = (table[EXIT] == table.groupby(ID)[EXIT].transform("max")).to_numpy()
        return terminal & not_churned
    if design.active_as_of is None:
        return not_churned
    # Censored AT the snapshot = still active; censored earlier = a non-churn exit (TNR003's
    # informative-censoring case), which is not a current customer. Same to_tenure computation as
    # the canonical exit, so the comparison is exact up to float noise.
    snapshot = np.clip(to_tenure(design.active_as_of, table[ORIGIN], design.time_unit), 0.0, None)
    return not_churned & (table[EXIT].to_numpy(dtype=float) >= snapshot - 1e-9)


def _assign_groups(survival, rows: pd.DataFrame, by) -> np.ndarray:
    """Map each customer to one of the estimator's group curves."""
    known = survival.groups
    if by is None:
        if len(known) != 1:
            raise TenureValidationError(
                f"The estimator has {len(known)} group curves ({known}); pass by= the same "
                "column(s) it was fit with so each customer is valued on their group's curve."
            )
        return np.full(len(rows), known[0], dtype=object)
    labels, _ = _group_labels(rows, by)
    unknown = sorted(set(labels) - set(known))
    if unknown:
        raise TenureValidationError(
            f"Customer group(s) {unknown} have no fitted curve (fitted groups: {known}). Check "
            "that by= matches the column(s) the estimator was fit with."
        )
    return labels.to_numpy(dtype=object)


@dataclass(frozen=True)
class _Terms:
    """The valuation terms shared by every customer."""

    requested: float  # forward window, in the time unit
    length: float  # one margin period, in the time unit
    discount: float  # per-period rate, periods counted from today
    clock: str  # what a margin schedule's periods count: "tenure" or "forward"
    billing_timing: str = "prorated"
    time_unit: str = "day"


def _customer_billing_info(design, rows: pd.DataFrame) -> tuple[list, list, list]:
    """Per-customer ``(origins, anchors, cycle_months)`` for upfront residual valuation."""
    n = len(rows)
    cyc_col = getattr(design, "billing_cycle_col", None)
    if cyc_col is None or cyc_col not in rows.columns:
        return [None] * n, [None] * n, [None] * n
    anchor_col = getattr(design, "cycle_anchor_col", None)
    cycle_map = getattr(design, "cycle_months", None) or {}
    origins = [pd.Timestamp(x) for x in pd.to_datetime(rows[ORIGIN]).tolist()]
    if anchor_col is not None and anchor_col in rows.columns:
        anchors = [pd.Timestamp(x) for x in pd.to_datetime(rows[anchor_col]).tolist()]
    else:
        anchors = list(origins)
    c_months = [int(cycle_map[str(c)]) for c in rows[cyc_col].tolist()]
    return origins, anchors, c_months


def _guard_pooled_mixed_cadences(survival, groups, design, rows: pd.DataFrame) -> None:
    """Refuse silent upfront residual LTV on a pooled curve mixing heterogeneous cadences."""
    cyc_col = getattr(design, "billing_cycle_col", None)
    for label in pd.unique(groups):
        curve = survival.curve(label)
        if curve.billing_cycle == "__mixed__":
            raise TenureValidationError(
                f"Cannot compute upfront residual_ltv on pooled group {label!r} containing "
                "heterogeneous billing cycles. Fit separate curves per cadence (e.g. "
                "KaplanMeier().fit(design, by='billing_cycle')) and pass by='billing_cycle', "
                "or use DiscreteHazard."
            )
        if cyc_col is not None and cyc_col in rows.columns:
            mask = groups == label
            distinct = sorted(pd.unique(rows.loc[mask, cyc_col].astype(str)).tolist())
            if len(distinct) > 1:
                raise TenureValidationError(
                    f"Cannot compute upfront residual_ltv: curve group {label!r} pools "
                    f"heterogeneous billing cycles {distinct}. Fit separate curves per cadence "
                    f"with by={cyc_col!r} or use DiscreteHazard."
                )


def _window_value(area_at, s_now, t0, cap, margins, terms: _Terms):
    """Shared core: per-customer discounted, conditional, survival-weighted margin.

    ``margins`` holds one schedule row per customer. The window ``[t0, end]`` is cut at every
    forward period boundary (``t0 + k L``, where the discount steps) and, for a tenure-clock
    schedule, at every tenure where the margin changes (``j L``). Each resulting segment has one
    margin and one discount factor, and its exact integral comes from differences of
    ``area_at``, the cumulative area under each customer's S from tenure 0.
    """
    length = terms.length
    end = np.minimum(t0 + terms.requested, cap)
    eff = np.maximum(end - t0, 0.0)
    n_periods = max(int(math.ceil(terms.requested / length)), 1)
    points = t0[:, None] + np.arange(n_periods + 1, dtype=float)[None, :] * length
    if terms.clock == "tenure" and margins.shape[1] > 1:
        changes = np.arange(1, margins.shape[1], dtype=float) * length
        points = np.concatenate([points, np.broadcast_to(changes, (len(t0), len(changes)))], 1)
    # Confined to [t0, end]. A customer already past support (end < t0) gets all-equal points,
    # i.e. zero-width segments, and is reported as NaN below.
    points = np.sort(np.minimum(np.maximum(points, t0[:, None]), end[:, None]), axis=1)
    pieces = np.diff(area_at(points), axis=1)
    mid = (points[:, :-1] + points[:, 1:]) / 2.0
    forward = np.clip(np.floor((mid - t0[:, None]) / length), 0, n_periods - 1)
    index = np.floor(mid / length) if terms.clock == "tenure" else forward
    index = np.clip(index, 0, margins.shape[1] - 1).astype(int)
    margin = np.take_along_axis(margins, index, axis=1)
    raw = (pieces * margin * (1.0 + terms.discount) ** (-forward)).sum(axis=1) / length
    supported = (eff > 0.0) & (s_now > 0.0)
    value = np.where(supported, raw / np.where(s_now > 0.0, s_now, 1.0), np.nan)
    return value, np.where(supported, eff, 0.0)


def _step_area(times: np.ndarray, survival: np.ndarray):
    """Vectorized cumulative area of a right-continuous step curve anchored at (0, 1)."""
    times = np.asarray(times, dtype=float)
    survival = np.asarray(survival, dtype=float)
    if times[0] > 0.0:
        times = np.insert(times, 0, 0.0)
        survival = np.insert(survival, 0, 1.0)
    cumulative = np.concatenate([[0.0], np.cumsum(survival[:-1] * np.diff(times))])

    def area(x):
        x = np.asarray(x, dtype=float)
        j = np.clip(np.searchsorted(times, x, side="right") - 1, 0, None)
        return cumulative[j] + survival[j] * (x - times[j])

    return area


def _curve_area(curve: GroupCurve):
    """Cumulative-area function for any GroupCurve, exact for each curve family."""
    if type(curve) is GroupCurve:
        return _step_area(curve.times, curve.survival)
    if isinstance(curve, HybridGroupCurve):
        emp = _curve_area(curve.empirical)
        mod = _curve_area(curve.modeled)
        b = curve.boundary
        emp_b = float(emp(np.array([b]))[0])
        mod_b = float(mod(np.array([b]))[0])

        def hybrid_area(x):
            x = np.asarray(x, dtype=float)
            head = emp(np.minimum(x, b))
            tail = curve.scale * (mod(np.maximum(x, b)) - mod_b)
            return np.where(x <= b, head, emp_b + tail)

        return hybrid_area

    if isinstance(curve, ParametricGroupCurve):
        # Smooth closed-form S: integrate every gap between the sorted unique query points in ONE
        # adaptive vector quadrature (each gap mapped to [0, 1]), then chain the pieces. Same
        # adaptive-quadrature accuracy as ParametricGroupCurve.integral, without a call per point.
        def parametric_area(x):
            x = np.asarray(x, dtype=float)
            points, inverse = np.unique(x, return_inverse=True)
            lo = np.concatenate([[0.0], points[:-1]])
            width = points - lo

            def integrand(s):
                return curve.at(lo + s * width)[0] * width

            pieces, _ = quad_vec(integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=400)
            return np.cumsum(pieces)[inverse].reshape(x.shape)

        return parametric_area

    # Any other curve family: chain the curve's own exact integral() over the sorted unique query
    # points (customers share tenures, so this stays small).
    def generic_area(x):
        x = np.asarray(x, dtype=float)
        points, inverse = np.unique(x, return_inverse=True)
        pieces = [curve.integral(0.0, float(points[0]))]
        pairs = zip(points[:-1], points[1:], strict=True)
        pieces += [curve.integral(float(a), float(b)) for a, b in pairs]
        return np.cumsum(pieces)[inverse].reshape(x.shape)

    return generic_area


def _grouped_values(survival, groups, t0, margins, terms, min_at_risk, billing_info):
    origins, anchors, c_months = billing_info
    value = np.full(len(t0), np.nan)
    eff = np.zeros(len(t0))
    for label in pd.unique(groups):
        mask = groups == label
        idxs = np.flatnonzero(mask)
        curve = survival.curve(label)
        s_now = curve.at(t0[mask])[0]
        cap = curve.effective_horizon(np.inf, min_at_risk)
        if terms.billing_timing == "prorated":
            value[mask], eff[mask] = _window_value(
                _curve_area(curve), s_now, t0[mask], cap, margins[mask], terms
            )
        else:
            for local_i, global_i in enumerate(idxs):
                cm = c_months[global_i] if c_months[global_i] is not None else curve.cycle_months
                v_i, e_i = upfront_customer_value(
                    lambda x, c=curve: c.at(x)[0],
                    s_now=float(s_now[local_i]),
                    t0=float(t0[global_i]),
                    cap=float(cap),
                    requested=terms.requested,
                    schedule=margins[global_i],
                    margin_clock=terms.clock,
                    period_len=terms.length,
                    discount_rate=terms.discount,
                    origin=origins[global_i],
                    anchor=anchors[global_i],
                    cycle_months=cm,
                    time_unit=terms.time_unit,
                )
                value[global_i] = v_i
                eff[global_i] = e_i
    return value, eff


def _discrete_values(model, rows, t0, margins, terms, min_at_risk, billing_info):
    """Per-customer curves from a fitted DiscreteHazard model (prorated or upfront)."""
    origins, anchors, c_months = billing_info
    prof = rows.copy()
    cust_labels = [f"__cust_{i}" for i in range(len(prof))]
    prof.index = pd.Index(cust_labels)
    sf = model.predict_survival(prof)

    value = np.full(len(t0), np.nan)
    eff = np.zeros(len(t0))
    for i, label in enumerate(cust_labels):
        curve = sf.curve(label)
        s_now = float(curve.at(np.array([t0[i]]))[0][0])
        cap = curve.effective_horizon(np.inf, min_at_risk)
        if terms.billing_timing == "prorated":
            v_arr, e_arr = _window_value(
                _curve_area(curve),
                np.array([s_now]),
                np.array([t0[i]]),
                cap,
                margins[[i]],
                terms,
            )
            value[i] = float(v_arr[0])
            eff[i] = float(e_arr[0])
        else:
            cm = c_months[i] if c_months[i] is not None else curve.cycle_months
            value[i], eff[i] = upfront_customer_value(
                lambda x, c=curve: c.at(x)[0],
                s_now=s_now,
                t0=float(t0[i]),
                cap=float(cap),
                requested=terms.requested,
                schedule=margins[i],
                margin_clock=terms.clock,
                period_len=terms.length,
                discount_rate=terms.discount,
                origin=origins[i],
                anchor=anchors[i],
                cycle_months=cm,
                time_unit=terms.time_unit,
            )
    return value, eff


def _cox_values(model, design, positions, t0, margins, terms, min_at_risk, billing_info):
    """Per-customer curves from the Cox model, in chunks; same support cap as predict_survival."""
    origins, anchors, c_months = billing_info
    risk_times, n_at_risk, last_event_time = model._support
    support = GroupCurve(
        times=np.array([0.0]),
        survival=np.array([1.0]),
        ci_lower=np.array([1.0]),
        ci_upper=np.array([1.0]),
        median=np.inf,
        risk_times=risk_times,
        n_at_risk=n_at_risk,
        last_event_time=last_event_time,
    )
    cap = support.effective_horizon(np.inf, min_at_risk)
    encoded = model.encode_for_prediction(design).iloc[positions]

    value = np.empty(len(t0))
    eff = np.empty(len(t0))
    for start in range(0, len(t0), _COX_CHUNK):
        chunk = slice(start, start + _COX_CHUNK)
        predicted = predict_survival_aligned(model.fitter, encoded.iloc[chunk])
        times = predicted.index.to_numpy(dtype=float)
        surv = predicted.to_numpy(dtype=float).T  # (customers, times)
        if times[0] > 0.0:
            times = np.insert(times, 0, 0.0)
            surv = np.insert(surv, 0, 1.0, axis=1)

        t_chunk = t0[chunk]
        j_now = np.clip(np.searchsorted(times, t_chunk, side="right") - 1, 0, None)
        s_now = surv[np.arange(len(t_chunk)), j_now]

        if terms.billing_timing == "prorated":
            cumulative = np.concatenate(
                [np.zeros((surv.shape[0], 1)), np.cumsum(surv[:, :-1] * np.diff(times), axis=1)],
                axis=1,
            )

            def area(x, surv=surv, cumulative=cumulative, times=times):
                j = np.clip(np.searchsorted(times, x, side="right") - 1, 0, None)
                base = np.take_along_axis(cumulative, j, axis=1)
                return base + np.take_along_axis(surv, j, axis=1) * (x - times[j])

            value[chunk], eff[chunk] = _window_value(
                area, s_now, t_chunk, cap, margins[chunk], terms
            )
        else:
            for local_i in range(len(t_chunk)):
                global_i = start + local_i
                s_row = surv[local_i]

                def _step_lookup(x, sr=s_row, tm=times):
                    idx = np.clip(np.searchsorted(tm, x, side="right") - 1, 0, len(tm) - 1)
                    return sr[idx]

                value[global_i], eff[global_i] = upfront_customer_value(
                    _step_lookup,
                    s_now=float(s_now[local_i]),
                    t0=float(t_chunk[local_i]),
                    cap=float(cap),
                    requested=terms.requested,
                    schedule=margins[global_i],
                    margin_clock=terms.clock,
                    period_len=terms.length,
                    discount_rate=terms.discount,
                    origin=origins[global_i],
                    anchor=anchors[global_i],
                    cycle_months=c_months[global_i],
                    time_unit=terms.time_unit,
                )
    return value, eff

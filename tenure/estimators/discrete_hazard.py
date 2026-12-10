"""Discrete-time hazard estimator (T-20): pure numpy/scipy Newton-IRLS.

Fits discrete-time complementary log-log (``"cloglog"``) and logistic (``"logit"``) hazard models
on compact ``StudyDesign`` objects (single-spell or interval, with or without
``billing_cycle_col``) by expanding internally via :func:`expand_person_period`.

Key guarantees (DB-4, Canonical Renewal-Timestamp Rule):
- **Zero new dependencies:** pure ``numpy`` + ``scipy.linalg`` + ``scipy.stats``.
- **Exact two-component likelihood:** point-in-time renewal opportunities
  (``is_renewal_period == 1``, ``exposure == 1``) are separated from partial-exposure off-cycle
  intervals (``is_renewal_period == 0``, ``exposure in (0, 1]``), with exact interval-splitting
  invariance under both ``"cloglog"`` and ``"logit"``. Both links are globally strictly concave
  in ``beta`` for all ``exposure > 0``.
- **Explicit degeneracy contract:** rank-deficient design matrices, complete or quasi-complete
  separation (zero-event periods or cadence/covariate cells), and unsupported cadence/phase
  combinations at prediction time either raise a clear ``TenureValidationError`` (when
  ``penalizer == 0``) or use explicit L2 ridge stabilization (when ``penalizer > 0``) -- never
  silent ``NaN`` Wald SEs or fabricated tail extrapolation.
- **Standard Tenure interface:** ``.predict_survival(...)`` returns a ``SurvivalFunction`` with
  exact per-cadence support (honoring TNR005), plugging directly into ``retention_at``, ``rmst``,
  ``survival_weighted_ltv``, ``summarize``, and plotting.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy import linalg, stats
from scipy.special import expit

from tenure._billing import (
    DEFAULT_CYCLE_MONTHS,
    renewal_dates_in_window,
)
from tenure._frame import (
    ORIGIN,
    as_estimator_frame,
    ensure_estimable,
    unit_factor,
)
from tenure.estimators._person_period import (
    PersonPeriodTable,
    _period_boundary,
    discrete_log_likelihood,
    expand_person_period,
    row_hazard,
)
from tenure.estimators.cox import require_covariates
from tenure.estimators.survival import GroupCurve, SurvivalFunction
from tenure.exceptions import TenureValidationError

_LINKS = ("cloglog", "logit")
_BASE_PERIODS = ("month", "week", "day")
_BASELINES = ("period", "constant", "log_period", "quadratic")
_ZERO_EXPOSURE_FLOOR = 1.0 / 30.4375
_SEPARATION_BETA_BOUND = 25.0
_SINGULAR_COND_LIMIT = 1e12
_SINGULAR_EIG_MIN = 1e-12


def _a_over_expm1(a: np.ndarray) -> np.ndarray:
    """Numerically stable ``a / expm1(a)`` for ``a >= 0`` (no 0/0 or overflow)."""
    small = a < 1e-4
    large = a > 35.0
    mid = ~(small | large)
    out = np.empty_like(a, dtype=float)
    if small.any():
        as_ = a[small]
        out[small] = 1.0 - 0.5 * as_ + (as_ * as_) / 12.0 - (as_**4) / 720.0
    if mid.any():
        am = a[mid]
        exp_neg = np.exp(-am)
        out[mid] = am * exp_neg / (-np.expm1(-am))
    if large.any():
        al = a[large]
        out[large] = al * np.exp(-al)
    return out


def _score_and_weight(
    y: np.ndarray,
    eta: np.ndarray,
    e_eff: np.ndarray,
    *,
    link: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-row first derivative ``u_i = d ell_i / d eta_i`` and negative second derivative
    ``w_i = -d^2 ell_i / d eta_i^2 >= 0`` of :func:`discrete_log_likelihood`.

    Both ``"cloglog"`` and ``"logit"`` are globally strictly concave for every ``e_eff > 0``, so
    ``w_i > 0`` on all active rows (``e_eff > 0``). Rows with ``e_eff == 0`` (zero-exposure
    censored rows) get ``u_i = 0, w_i = 0``.
    """
    active = e_eff > 0.0
    u = np.zeros_like(eta, dtype=float)
    w = np.zeros_like(eta, dtype=float)
    if not active.any():
        return u, w

    ya = y[active]
    ea = e_eff[active]
    eta_a = eta[active]
    ev = ya == 1.0
    cens = ~ev

    ua = np.empty_like(eta_a, dtype=float)
    wa = np.empty_like(eta_a, dtype=float)

    if link == "cloglog":
        eta_c = np.clip(eta_a, -500.0, 50.0)
        a = ea * np.exp(eta_c)
        if cens.any():
            ac = a[cens]
            ua[cens] = -ac
            wa[cens] = ac
        if ev.any():
            ae = a[ev]
            ua[ev] = _a_over_expm1(ae)
            small = ae < 1e-3
            large = ae > 35.0
            mid = ~(small | large)
            we = np.empty_like(ae, dtype=float)
            if small.any():
                as_ = ae[small]
                # Exact Taylor expansion: a/2 - a^2/6 + a^4/180 + O(a^5)
                we[small] = 0.5 * as_ - (as_ * as_) / 6.0 + (as_**4) / 180.0
            if mid.any():
                am = ae[mid]
                exp_neg = np.exp(-am)
                h = -np.expm1(-am)
                we[mid] = am * exp_neg * (am + np.expm1(-am)) / (h * h)
            if large.any():
                al = ae[large]
                exp_neg = np.exp(-al)
                we[large] = al * (al - 1.0) * exp_neg
            wa[ev] = np.maximum(we, 0.0)
    else:
        # link == "logit": 1 - h = exp(-e * softplus(eta))
        sigma = expit(eta_a)
        one_minus_sigma = expit(-eta_a)
        m = np.logaddexp(0.0, eta_a)
        a = ea * m

        if cens.any():
            ua[cens] = -ea[cens] * sigma[cens]
            wa[cens] = ea[cens] * sigma[cens] * one_minus_sigma[cens]

        if ev.any():
            ee = ea[ev]
            eta_e = eta_a[ev]
            sig_e = sigma[ev]
            oms_e = one_minus_sigma[ev]
            me = m[ev]
            ae = a[ev]

            unit = ee == 1.0
            frac = ~unit
            ue = np.empty_like(eta_e, dtype=float)
            we = np.empty_like(eta_e, dtype=float)

            # Fast exact path for e == 1 (all renewal rows and all full-period off-cycle rows).
            if unit.any():
                ue[unit] = oms_e[unit]
                we[unit] = sig_e[unit] * oms_e[unit]

            if frac.any():
                ef = ee[frac]
                eta_f = eta_e[frac]
                sig_f = sig_e[frac]
                oms_f = oms_e[frac]
                mf = me[frac]
                af = ae[frac]

                # Score: (sigma / m) * (a / expm1(a)), avoiding 0/0 when eta << 0.
                very_neg = eta_f < -20.0
                ratio_sm = np.empty_like(eta_f, dtype=float)
                if very_neg.any():
                    exp_eta = np.exp(np.clip(eta_f[very_neg], -500.0, -20.0))
                    ratio_sm[very_neg] = 1.0 - 0.5 * exp_eta + (exp_eta * exp_eta) / 12.0
                if (~very_neg).any():
                    ratio_sm[~very_neg] = sig_f[~very_neg] / mf[~very_neg]
                ue[frac] = ratio_sm * _a_over_expm1(af)

                # Curvature: exact formula for moderate/large m, Taylor series for tiny m.
                small_m = mf < 1e-3
                large_a = (~small_m) & (af > 35.0)
                mid_f = (~small_m) & (~large_a)
                wf = np.empty_like(eta_f, dtype=float)

                if small_m.any():
                    es = ef[small_m]
                    ms = mf[small_m]
                    ss = sig_f[small_m]
                    omss = oms_f[small_m]
                    # Exact expansion of (e*e^{(e+1)m} - (e+1)*e^{em} + 1) / (e^{em} - 1)^2
                    # = ((e + 1) / (2e)) * (1 + (1 - e)/3 * m + (e^2 - 3e + 1)/18 * m^2 + O(m^3))
                    poly = (
                        1.0
                        + ((1.0 - es) / 3.0) * ms
                        + ((es * es - 3.0 * es + 1.0) / 18.0) * (ms * ms)
                    )
                    wf[small_m] = 0.5 * (es + 1.0) * ss * omss * poly

                if mid_f.any():
                    em = ef[mid_f]
                    sm = sig_f[mid_f]
                    omsm = oms_f[mid_f]
                    am = af[mid_f]
                    exp_neg = np.exp(-am)
                    h = -np.expm1(-am)
                    esig = em * sm
                    wf[mid_f] = (exp_neg / (h * h)) * (esig * esig - h * esig * omsm)

                if large_a.any():
                    el = ef[large_a]
                    sl = sig_f[large_a]
                    omsl = oms_f[large_a]
                    al = af[large_a]
                    exp_neg = np.exp(-al)
                    esig = el * sl
                    wf[large_a] = exp_neg * (esig * esig - esig * omsl)

                we[frac] = np.maximum(wf, 0.0)

            ua[ev] = ue
            wa[ev] = we

    u[active] = ua
    w[active] = wa
    return u, w


def _penalized_nll(
    beta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    exposure: np.ndarray,
    is_renewal: np.ndarray,
    *,
    link: str,
    penalizer: float,
    prior_center: np.ndarray,
) -> float:
    eta = X @ beta
    ll = discrete_log_likelihood(
        y,
        eta,
        exposure,
        is_renewal,
        link=link,
        zero_exposure_floor=_ZERO_EXPOSURE_FLOOR,
    )
    diff = beta - prior_center
    penalty = 0.5 * penalizer * float(diff @ diff)
    return -ll + penalty


def _solve_newton(
    X: np.ndarray,
    y: np.ndarray,
    exposure: np.ndarray,
    is_renewal: np.ndarray,
    *,
    link: str,
    penalizer: float,
    prior_center: np.ndarray,
    max_iter: int,
    tol: float,
    alpha: float,
) -> dict:
    """Damped Newton-Raphson / IRLS solver with Armijo backtracking and degeneracy guards."""
    n, p = X.shape
    ren_mask = is_renewal == 1
    e_eff = np.where(ren_mask, 1.0, exposure)
    e_eff = np.where((y == 1.0) & (e_eff == 0.0), _ZERO_EXPOSURE_FLOOR, e_eff)

    beta = prior_center.copy()
    obj = _penalized_nll(
        beta,
        X,
        y,
        exposure,
        is_renewal,
        link=link,
        penalizer=penalizer,
        prior_center=prior_center,
    )
    eye_p = np.eye(p, dtype=float)
    converged = False
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        eta = X @ beta
        u, w = _score_and_weight(y, eta, e_eff, link=link)
        grad = -(X.T @ u) + penalizer * (beta - prior_center)
        if np.max(np.abs(grad)) <= tol:
            converged = True
            break

        H = (X.T * w) @ X + penalizer * eye_p
        # Solve H @ delta = -grad via Cholesky with gentle Levenberg-Marquardt damping if needed.
        delta = None
        damp = 0.0
        for _ in range(8):
            try:
                c_fac = linalg.cho_factor(H + damp * eye_p, lower=True, check_finite=False)
                delta = linalg.cho_solve(c_fac, -grad, check_finite=False)
                break
            except linalg.LinAlgError:
                damp = 1e-8 if damp == 0.0 else damp * 10.0
        if delta is None or not np.isfinite(delta).all():
            if penalizer == 0.0:
                raise TenureValidationError(
                    "Complete or quasi-complete separation detected during estimation "
                    "(singular Hessian). Refit with penalizer > 0 "
                    "(e.g. DiscreteHazard(penalizer=0.01))."
                )
            delta = -grad / max(float(np.linalg.norm(grad)), 1.0)

        # Ensure descent direction; fall back to negative gradient if numerically non-descent.
        slope = float(grad @ delta)
        if slope >= 0.0:
            delta = -grad
            slope = float(grad @ delta)

        # Clamp huge Newton jumps so exp(eta) stays well-conditioned before line search.
        max_step = float(np.max(np.abs(delta)))
        if max_step > 10.0:
            delta = delta * (10.0 / max_step)
            slope = float(grad @ delta)

        # Armijo backtracking line search on the exact penalized NLL.
        # Near the float64 optimum (where the true decrease |slope|/2 is smaller than a few ULPs
        # of obj ~ O(n)), summation rounding can make cand_obj exceed obj by a few ULPs even when
        # the full Newton step shrinks ||grad||_inf dramatically; accept such a step when
        # cand_grad_norm < 0.5 * grad_norm (standard Newton quadratic-regime safeguard).
        grad_norm = float(np.max(np.abs(grad)))
        ulp_slack = 64.0 * np.finfo(float).eps * max(abs(obj), 1.0)
        step = 1.0
        accepted = False
        beta_new = beta
        obj_new = obj
        while step >= 1e-12:
            cand = beta + step * delta
            cand_obj = _penalized_nll(
                cand,
                X,
                y,
                exposure,
                is_renewal,
                link=link,
                penalizer=penalizer,
                prior_center=prior_center,
            )
            if np.isfinite(cand_obj):
                if cand_obj <= obj + 1e-4 * step * slope:
                    beta_new = cand
                    obj_new = cand_obj
                    accepted = True
                    break
                if step == 1.0 and cand_obj <= obj + ulp_slack:
                    u_c, _ = _score_and_weight(y, X @ cand, e_eff, link=link)
                    g_c = -(X.T @ u_c) + penalizer * (cand - prior_center)
                    if float(np.max(np.abs(g_c))) < 0.5 * grad_norm:
                        beta_new = cand
                        obj_new = cand_obj
                        accepted = True
                        break
            step *= 0.5

        grad_tol_scaled = max(tol * max(n, 1), 1e-6)
        if not accepted:
            if grad_norm <= grad_tol_scaled:
                converged = True
                break
            raise TenureValidationError(
                "DiscreteHazard Newton-IRLS line search stalled before converging. "
                "Check for separation or scale covariates / set penalizer > 0."
            )

        step_norm = float(np.max(np.abs(beta_new - beta)))
        beta = beta_new
        obj = obj_new

        if penalizer == 0.0 and float(np.max(np.abs(beta))) > _SEPARATION_BETA_BOUND:
            raise TenureValidationError(
                "Complete or quasi-complete separation detected during estimation "
                "(coefficients diverging beyond finite MLE bounds). Refit with "
                "penalizer > 0 (e.g. DiscreteHazard(penalizer=0.01)) or a smoother baseline."
            )

        if step_norm <= tol:
            eta_chk = X @ beta
            u_chk, _ = _score_and_weight(y, eta_chk, e_eff, link=link)
            grad_chk = -(X.T @ u_chk) + penalizer * (beta - prior_center)
            if float(np.max(np.abs(grad_chk))) <= grad_tol_scaled:
                converged = True
                break

    if not converged:
        if penalizer == 0.0:
            raise TenureValidationError(
                f"DiscreteHazard failed to converge within max_iter={max_iter}. "
                "This often indicates quasi-complete separation; refit with penalizer > 0 "
                "(e.g. DiscreteHazard(penalizer=0.01)) or increase max_iter."
            )
        raise TenureValidationError(
            f"DiscreteHazard failed to converge within max_iter={max_iter}; increase max_iter."
        )

    # Final observed Fisher information & Wald inference.
    eta = X @ beta
    if penalizer == 0.0:
        # Albert & Anderson (1984): since every baseline spans the constant vector 1,
        # strict ordering min(eta[y==1]) > max(eta[y==0]) proves complete separation
        # (no finite unpenalized MLE exists; scale-invariant across any covariate units).
        ev_mask = y == 1.0
        if ev_mask.any() and (~ev_mask).any():
            if float(np.min(eta[ev_mask])) > float(np.max(eta[~ev_mask])):
                raise TenureValidationError(
                    "Complete separation detected: linear predictor strictly separates events "
                    "from non-events (no finite unpenalized MLE exists). Refit with "
                    "penalizer > 0 (e.g. DiscreteHazard(penalizer=0.01))."
                )
    _, w = _score_and_weight(y, eta, e_eff, link=link)
    H = (X.T * w) @ X + penalizer * eye_p
    H = 0.5 * (H + H.T)
    eigs = linalg.eigvalsh(H)
    eig_min = float(eigs[0])
    eig_max = float(eigs[-1])
    if eig_min <= _SINGULAR_EIG_MIN or (
        penalizer == 0.0 and eig_max / max(eig_min, 1e-300) > _SINGULAR_COND_LIMIT
    ):
        raise TenureValidationError(
            "Observed Fisher information is singular or severely ill-conditioned "
            "(complete/quasi-complete separation or near-collinearity). Refit with "
            "penalizer > 0 (e.g. DiscreteHazard(penalizer=0.01))."
        )

    c_fac = linalg.cho_factor(H, lower=True, check_finite=False)
    cov = linalg.cho_solve(c_fac, eye_p, check_finite=False)
    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov)
    if (diag < 0.0).any() or not np.isfinite(diag).all():
        raise TenureValidationError(
            "Parameter covariance matrix is not positive definite; refit with penalizer > 0."
        )
    se = np.sqrt(diag)
    z = beta / se
    p_value = 2.0 * stats.norm.sf(np.abs(z))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_lower = beta - z_crit * se
    ci_upper = beta + z_crit * se

    unpenalized_ll = discrete_log_likelihood(
        y,
        eta,
        exposure,
        is_renewal,
        link=link,
        zero_exposure_floor=_ZERO_EXPOSURE_FLOOR,
    )
    return {
        "beta": beta,
        "cov": cov,
        "se": se,
        "z": z,
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "log_likelihood": unpenalized_ll,
        "n_iter": n_iter,
        "converged": converged,
    }


def _compute_support(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Delayed-entry KM at-risk support, last event time, and max observed exit tenure."""
    ef = as_estimator_frame(table)
    max_exit = float(ef.duration.max()) if len(ef.duration) else 0.0
    if len(ef.duration) == 0:
        return np.array([0.0]), np.array([0.0]), 0.0, 0.0
    kmf = KaplanMeierFitter().fit(durations=ef.duration, event_observed=ef.event, entry=ef.entry)
    event_table = kmf.event_table
    risk_times = event_table.index.to_numpy(dtype=float)
    n_at_risk = event_table["at_risk"].to_numpy(dtype=float)
    events = risk_times[event_table["observed"].to_numpy(dtype=float) > 0]
    last_event_time = float(events.max()) if events.size else 0.0
    return risk_times, n_at_risk, last_event_time, max_exit


class DiscreteHazard:
    """Discrete-time survival hazard estimator with renewal-opportunity & off-cycle separation.

    Fits a complementary log-log (``link="cloglog"``, exact discrete proportional hazards) or
    logistic (``link="logit"``) discrete-time hazard model directly on compact ``StudyDesign``
    objects (single-spell or interval, with or without ``billing_cycle_col``).

    Args:
        link: ``"cloglog"`` (default, exact discrete PH with ``log(exposure)`` offset) or
            ``"logit"`` (sub-period survival power law, invariant to interval splitting).
        penalizer: Non-negative L2 ridge penalty (default ``0.0``). Set ``penalizer > 0`` (e.g.
            ``0.01``) to stabilize zero-event periods, sparse cadence cells, or near-collinearity.
        base_period: Tenure grid period -- ``"month"`` (default), ``"week"``, or ``"day"``.
        renewal_tolerance: Days around a scheduled renewal date classified as a renewal-boundary
            churn rather than an off-cycle churn (default ``3.0``; pass ``0.0`` for exact-date
            matching).
        baseline: Baseline tenure hazard parameterization -- ``"period"`` (default, saturated
            nonparametric per-period indicators), ``"log_period"``, ``"quadratic"``, or
            ``"constant"``.
        include_cycle_interactions: When ``billing_cycle_col`` has 2+ cadences and observed
            renewals, include ``is_renewal_period * billing_cycle`` interactions so every cadence
            gets its own renewal-boundary and off-cycle hazard (default ``True``).
        max_iter: Maximum Newton-IRLS iterations (default ``100``).
        tol: Gradient / step convergence tolerance (default ``1e-10``).
        alpha: Significance level for Wald confidence intervals in ``.summary`` (default ``0.05``).
    """

    def __init__(
        self,
        link: str = "cloglog",
        penalizer: float = 0.0,
        base_period: str = "month",
        renewal_tolerance: float = 3.0,
        *,
        baseline: str = "period",
        include_cycle_interactions: bool = True,
        max_iter: int = 100,
        tol: float = 1e-10,
        alpha: float = 0.05,
    ) -> None:
        if link not in _LINKS:
            raise TenureValidationError(f"Unsupported link {link!r}; choose from {list(_LINKS)}.")
        if not np.isfinite(float(penalizer)) or float(penalizer) < 0.0:
            raise TenureValidationError(f"penalizer must be finite and >= 0; got {penalizer!r}.")
        if base_period not in _BASE_PERIODS:
            raise TenureValidationError(
                f"Unsupported base_period {base_period!r}; choose from {list(_BASE_PERIODS)}."
            )
        if not np.isfinite(float(renewal_tolerance)) or float(renewal_tolerance) < 0.0:
            raise TenureValidationError(
                f"renewal_tolerance must be finite and >= 0; got {renewal_tolerance!r}."
            )
        if baseline not in _BASELINES:
            raise TenureValidationError(
                f"Unsupported baseline {baseline!r}; choose from {list(_BASELINES)}."
            )
        if int(max_iter) < 1:
            raise TenureValidationError(f"max_iter must be >= 1; got {max_iter!r}.")
        if not np.isfinite(float(tol)) or float(tol) <= 0.0:
            raise TenureValidationError(f"tol must be finite and > 0; got {tol!r}.")
        if not (0.0 < float(alpha) < 1.0):
            raise TenureValidationError(f"alpha must be in (0, 1); got {alpha!r}.")

        self.link = link
        self.penalizer = float(penalizer)
        self.base_period = base_period
        self.renewal_tolerance = float(renewal_tolerance)
        self.baseline = baseline
        self.include_cycle_interactions = bool(include_cycle_interactions)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.alpha = float(alpha)

        # Fitted state
        self._fitted = False
        self._design = None
        self._pp: PersonPeriodTable | None = None
        self._feature_names: list[str] = []
        self._periods: list[int] = []
        self._max_period: int = 0
        self._period_scale: float = 1.0
        self._billing_cycle_col: str | None = None
        self._cycle_anchor_col: str | None = None
        self._cycle_months_map: dict[str, int] = {}
        self._cycle_levels: list[str] = []
        self._cycle_baseline: str | None = None
        self._renewal_baseline_cycle: str | None = None
        self._has_renewal_term: bool = False
        self._cycle_interaction_levels: list[str] = []
        self._cycle_observed_renewal: dict[str, bool] = {}
        self._cycle_observed_off_cycle: dict[str, bool] = {}
        self._cycle_max_period: dict[str, int] = {}
        self._user_cov_cols: list[str] = []
        self._encoded_cov_names: list[str] = []
        self._common_origin: pd.Timestamp | None = None
        self._support: tuple[np.ndarray, np.ndarray, float, float] | None = None
        self._cycle_support: dict[str, tuple[np.ndarray, np.ndarray, float, float]] = {}

        self.params_: pd.Series | None = None
        self.cov_: pd.DataFrame | None = None
        self._summary: pd.DataFrame | None = None
        self.log_likelihood_: float | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("DiscreteHazard is not fitted yet; call .fit(design) first.")

    @property
    def design(self):
        """The ``StudyDesign`` this model was fit on."""
        self._require_fitted()
        return self._design

    @property
    def person_period_(self) -> PersonPeriodTable:
        """The expanded training :class:`PersonPeriodTable`."""
        self._require_fitted()
        return self._pp  # type: ignore[return-value]

    @property
    def summary(self) -> pd.DataFrame:
        """Tidy coefficient table (covariate, coef, exp_coef, se, z, p_value, CI bounds)."""
        self._require_fitted()
        return self._summary.copy()  # type: ignore[union-attr]

    # --- Design-matrix construction ------------------------------------------------------------

    def _encode_user_covariates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode user covariates via the FITTED design's mappings, excluding billing_cycle_col."""
        if not self._user_cov_cols:
            return pd.DataFrame(index=df.index)
        raw_encoded = self._design.encode_covariates(df)
        if self._billing_cycle_col is not None and self._billing_cycle_col in (
            self._design.covariate_cols or []
        ):
            # Drop billing_cycle dummies from the user-covariate block (encoded in cycle block).
            m = self._design.covariate_mappings.get(self._billing_cycle_col, {})
            if m.get("kind") == "categorical":
                drop_cols = [f"{self._billing_cycle_col}_{lvl}" for lvl in m["levels"][1:]]
            else:
                drop_cols = [self._billing_cycle_col]
            raw_encoded = raw_encoded.drop(
                columns=[c for c in drop_cols if c in raw_encoded.columns]
            )
        return raw_encoded

    def _build_feature_matrix(
        self,
        periods: np.ndarray,
        is_renewal: np.ndarray,
        billing_cycles: np.ndarray | None,
        encoded_covs: pd.DataFrame,
    ) -> np.ndarray:
        """Assemble feature matrix ``X`` matching ``self._feature_names`` column order."""
        n = len(periods)
        cols: list[np.ndarray] = []

        # 1. Baseline tenure block
        if self.baseline == "period":
            for k in self._periods:
                cols.append((periods == k).astype(float))
        elif self.baseline == "constant":
            cols.append(np.ones(n, dtype=float))
        elif self.baseline == "log_period":
            cols.append(np.ones(n, dtype=float))
            cols.append(np.log(periods.astype(float)))
        elif self.baseline == "quadratic":
            t_s = (periods.astype(float) - 1.0) / self._period_scale
            cols.append(np.ones(n, dtype=float))
            cols.append(t_s)
            cols.append(t_s * t_s)

        # 2. Billing-cycle & renewal-opportunity block
        if self._billing_cycle_col is not None:
            ren_f = (is_renewal == 1).astype(float)
            cyc_arr = np.asarray(billing_cycles, dtype=object)
            if self._has_renewal_term:
                cols.append(ren_f)
            for lvl in self._cycle_levels[1:]:
                cols.append((cyc_arr == lvl).astype(float))
            for lvl in self._cycle_interaction_levels:
                cols.append(ren_f * (cyc_arr == lvl).astype(float))

        # 3. User covariates block
        if self._encoded_cov_names:
            aligned = encoded_covs.reindex(columns=self._encoded_cov_names, fill_value=0.0)
            for col in self._encoded_cov_names:
                cols.append(aligned[col].to_numpy(dtype=float))

        return np.column_stack(cols) if cols else np.empty((n, 0), dtype=float)

    def _check_structural_degeneracies(
        self, X: np.ndarray, y: np.ndarray, periods: np.ndarray
    ) -> None:
        """Enforce DB-4 degeneracy contract before running Newton-IRLS."""
        n, p = X.shape
        if n < p and self.penalizer == 0.0:
            raise TenureValidationError(
                f"Design matrix has more parameters ({p}) than active person-period rows ({n}). "
                "Use a smoother baseline (e.g. baseline='log_period') or set penalizer > 0."
            )

        # Rank deficiency check via SVD + pivoted QR.
        s = linalg.svdvals(X)
        tol_rank = max(n, p) * np.finfo(float).eps * (float(s[0]) if s.size else 1.0)
        rank = int(np.sum(s > tol_rank))
        if rank < p and self.penalizer == 0.0:
            _, _, piv = linalg.qr(X, pivoting=True)
            dep_cols = [self._feature_names[int(i)] for i in piv[rank:]]
            raise TenureValidationError(
                f"Design matrix is rank-deficient (rank {rank} < {p} parameters); "
                f"collinear or constant column(s): {dep_cols}. Drop redundant covariates or "
                "refit with penalizer > 0 (e.g. DiscreteHazard(penalizer=0.01))."
            )

        if self.penalizer > 0.0:
            return

        # Complete-separation check for zero-event / all-event periods and binary indicators.
        if self.baseline == "period":
            zero_periods = [k for k in self._periods if int(y[periods == k].sum()) == 0]
            if zero_periods:
                raise TenureValidationError(
                    f"Complete separation detected: period(s) {zero_periods} have 0 observed "
                    "events (unpenalized MLE hazard is 0, coefficient -> -inf). Refit with "
                    "penalizer > 0 (e.g. DiscreteHazard(penalizer=0.01)) or a smooth baseline "
                    "(baseline='log_period' or 'quadratic')."
                )
            full_periods = [
                k for k in self._periods if int(y[periods == k].sum()) == int((periods == k).sum())
            ]
            if full_periods:
                raise TenureValidationError(
                    f"Complete separation detected: period(s) {full_periods} have 100% events "
                    "(unpenalized MLE hazard is 1, coefficient -> +inf). Refit with "
                    "penalizer > 0 (e.g. DiscreteHazard(penalizer=0.01))."
                )

        # Check binary indicator columns (renewal, cadence dummies, interactions, categorical covs).
        for j, name in enumerate(self._feature_names):
            if name == "intercept" or name.startswith("period_"):
                continue
            col = X[:, j]
            uniq = np.unique(col)
            if set(uniq.tolist()).issubset({0.0, 1.0}) and len(uniq) == 2:
                m1 = col == 1.0
                n1 = int(m1.sum())
                ev1 = int(y[m1].sum())
                if ev1 == 0 or ev1 == n1:
                    kind = "0 observed events" if ev1 == 0 else "100% observed events"
                    raise TenureValidationError(
                        f"Complete separation detected on {name!r} ({kind} across {n1} row(s)). "
                        "Refit with penalizer > 0 (e.g. DiscreteHazard(penalizer=0.01))."
                    )

    # --- Fitting -------------------------------------------------------------------------------

    def fit(self, design) -> DiscreteHazard:
        """Fit the discrete-time hazard model on a validated ``StudyDesign``."""
        ensure_estimable(design)
        pp = expand_person_period(
            design,
            base_period=self.base_period,
            renewal_tolerance=self.renewal_tolerance,
        )
        df = pp.table
        if df.empty:
            raise TenureValidationError(
                "Expanded person-period table is empty; cannot fit DiscreteHazard."
            )

        y_all = df["event"].to_numpy(dtype=float)
        exp_all = df["exposure"].to_numpy(dtype=float)
        ren_all = df["is_renewal_period"].to_numpy(dtype=int)
        # Drop strictly zero-exposure censored rows (contribute identically 0 to likelihood).
        active = (ren_all == 1) | (exp_all > 0.0) | (y_all == 1.0)
        df_act = df.loc[active].reset_index(drop=True)
        y = df_act["event"].to_numpy(dtype=float)
        exposure = df_act["exposure"].to_numpy(dtype=float)
        is_renewal = df_act["is_renewal_period"].to_numpy(dtype=int)
        periods = df_act["period"].to_numpy(dtype=int)

        if int(y.sum()) == 0:
            raise TenureValidationError(
                "No churn events observed in design; DiscreteHazard requires at least one event."
            )
        if int(y.sum()) == len(y):
            raise TenureValidationError(
                "All person-period rows ended in events; cannot estimate hazard."
            )

        self._design = design
        self._pp = pp
        self._periods = sorted(int(k) for k in np.unique(periods))
        self._max_period = self._periods[-1]
        self._period_scale = float(max(self._max_period - 1, 1))

        if self.baseline == "log_period" and len(self._periods) < 2:
            raise TenureValidationError(
                "baseline='log_period' requires at least 2 distinct observed periods."
            )
        if self.baseline == "quadratic" and len(self._periods) < 3:
            raise TenureValidationError(
                "baseline='quadratic' requires at least 3 distinct observed periods."
            )

        # Billing-cycle metadata & per-cadence cell support
        self._billing_cycle_col = pp.billing_cycle_col
        self._cycle_anchor_col = pp.cycle_anchor_col
        self._cycle_months_map = dict(pp.cycle_months)
        self._cycle_levels = []
        self._cycle_baseline = None
        self._renewal_baseline_cycle = None
        self._has_renewal_term = False
        self._cycle_interaction_levels = []
        self._cycle_observed_renewal = {}
        self._cycle_observed_off_cycle = {}
        self._cycle_max_period = {}

        billing_cycles = None
        if self._billing_cycle_col is not None:
            billing_cycles = df_act[self._billing_cycle_col].astype(str).to_numpy()
            self._cycle_levels = sorted(pd.unique(billing_cycles).tolist())
            self._cycle_baseline = self._cycle_levels[0]
            for lvl in self._cycle_levels:
                m_lvl = billing_cycles == lvl
                self._cycle_observed_renewal[lvl] = bool(((is_renewal == 1) & m_lvl).any())
                self._cycle_observed_off_cycle[lvl] = bool(((is_renewal == 0) & m_lvl).any())
                self._cycle_max_period[lvl] = int(periods[m_lvl].max())

            n_ren = int((is_renewal == 1).sum())
            self._has_renewal_term = 0 < n_ren < len(is_renewal)
            if self._has_renewal_term and self.include_cycle_interactions:
                ren_cycles = [c for c in self._cycle_levels if self._cycle_observed_renewal[c]]
                if ren_cycles:
                    self._renewal_baseline_cycle = ren_cycles[0]
                    self._cycle_interaction_levels = ren_cycles[1:]

        # User covariates (strictly excluding billing_cycle_col if duplicated)
        cov_cols = list(getattr(design, "covariate_cols", []) or [])
        self._user_cov_cols = [c for c in cov_cols if c != self._billing_cycle_col]
        encoded_covs = self._encode_user_covariates(df_act)
        self._encoded_cov_names = list(encoded_covs.columns)

        # Assemble ordered feature names
        feature_names: list[str] = []
        if self.baseline == "period":
            feature_names.extend(f"period_{k}" for k in self._periods)
        elif self.baseline == "constant":
            feature_names.append("intercept")
        elif self.baseline == "log_period":
            feature_names.extend(["intercept", "log_period"])
        elif self.baseline == "quadratic":
            feature_names.extend(["intercept", "period_scaled", "period_scaled_sq"])

        if self._billing_cycle_col is not None:
            if self._has_renewal_term:
                feature_names.append("is_renewal_period")
            for lvl in self._cycle_levels[1:]:
                feature_names.append(f"{self._billing_cycle_col}_{lvl}")
            for lvl in self._cycle_interaction_levels:
                feature_names.append(f"is_renewal_period:{self._billing_cycle_col}_{lvl}")

        feature_names.extend(self._encoded_cov_names)
        self._feature_names = feature_names

        X = self._build_feature_matrix(periods, is_renewal, billing_cycles, encoded_covs)
        self._check_structural_degeneracies(X, y, periods)

        # Empirical pooled log-hazard prior center for baseline terms (ridge shrinks sparse
        # periods toward the cohort's empirical rate rather than toward h = 0.5).
        e_eff_init = np.where(is_renewal == 1, 1.0, exposure)
        e_eff_init = np.where((y == 1.0) & (e_eff_init == 0.0), _ZERO_EXPOSURE_FLOOR, e_eff_init)
        p_bar = float(np.clip(y.sum() / max(float(e_eff_init.sum()), 1e-12), 1e-6, 1.0 - 1e-6))
        eta_0 = (
            float(np.log(-np.log1p(-p_bar)))
            if self.link == "cloglog"
            else float(np.log(p_bar / (1.0 - p_bar)))
        )
        prior_center = np.zeros(len(feature_names), dtype=float)
        for j, name in enumerate(feature_names):
            if name == "intercept" or name.startswith("period_"):
                prior_center[j] = eta_0

        sol = _solve_newton(
            X,
            y,
            exposure,
            is_renewal,
            link=self.link,
            penalizer=self.penalizer,
            prior_center=prior_center,
            max_iter=self.max_iter,
            tol=self.tol,
            alpha=self.alpha,
        )

        self.params_ = pd.Series(sol["beta"], index=feature_names, name="coef")
        self.cov_ = pd.DataFrame(sol["cov"], index=feature_names, columns=feature_names)
        with np.errstate(over="ignore"):
            exp_coef = np.exp(np.clip(sol["beta"], -500.0, 500.0))
        self._summary = pd.DataFrame(
            {
                "covariate": feature_names,
                "coef": sol["beta"],
                "exp_coef": exp_coef,
                "se": sol["se"],
                "z": sol["z"],
                "p_value": sol["p_value"],
                "ci_lower": sol["ci_lower"],
                "ci_upper": sol["ci_upper"],
            }
        )
        self.log_likelihood_ = float(sol["log_likelihood"])
        self.n_iter_ = int(sol["n_iter"])
        self.converged_ = bool(sol["converged"])

        # Training cohort support (overall and per billing cycle) for TNR005 honesty
        canonical = design.derive()
        origins_unique = pd.to_datetime(canonical[ORIGIN]).dropna().unique()
        self._common_origin = pd.Timestamp(origins_unique[0]) if len(origins_unique) == 1 else None
        self._support = _compute_support(canonical)
        self._cycle_support = {}
        if self._billing_cycle_col is not None:
            for lvl in self._cycle_levels:
                sub = canonical.loc[canonical[self._billing_cycle_col].astype(str) == lvl]
                if not sub.empty:
                    self._cycle_support[lvl] = _compute_support(sub)

        self._fitted = True
        return self

    # --- Profile & cadence resolution helpers --------------------------------------------------

    @staticmethod
    def _as_frame(profiles) -> pd.DataFrame:
        if isinstance(profiles, pd.DataFrame):
            return profiles.copy()
        if isinstance(profiles, dict):
            return pd.DataFrame([profiles])
        return pd.DataFrame(profiles)

    def _validate_cycle_label(self, label: str) -> str:
        norm = str(label).strip().lower()
        if norm not in self._cycle_levels:
            raise TenureValidationError(
                f"Unseen billing_cycle {label!r}; model was fitted on {self._cycle_levels}."
            )
        return norm

    def _prepare_profiles(
        self,
        profiles,
        *,
        billing_cycle: str | None = None,
    ) -> tuple[pd.DataFrame, list[str], list[str | None]]:
        """Normalize ``profiles`` + ``billing_cycle`` into (frame, labels, per_row_cycles)."""
        cyc_col = self._billing_cycle_col

        if profiles is None:
            if self._user_cov_cols:
                raise TenureValidationError(
                    f"Model was fitted with covariate_cols={self._user_cov_cols}; "
                    "pass a profiles DataFrame or dict."
                )
            if cyc_col is None:
                if billing_cycle is not None:
                    raise TenureValidationError(
                        "Model was fitted without billing_cycle_col; cannot pass billing_cycle."
                    )
                return pd.DataFrame(index=[0]), ["all"], [None]
            if billing_cycle is not None:
                c = self._validate_cycle_label(billing_cycle)
                return pd.DataFrame({cyc_col: [c]}, index=[c]), [c], [c]
            df = pd.DataFrame({cyc_col: self._cycle_levels}, index=self._cycle_levels)
            return df, list(self._cycle_levels), list(self._cycle_levels)

        df = self._as_frame(profiles)
        if df.empty:
            raise TenureValidationError("profiles is empty.")
        if self._user_cov_cols:
            require_covariates(df, self._user_cov_cols)

        # Resolve per-row billing_cycle
        cycles: list[str | None]
        if cyc_col is None:
            if billing_cycle is not None:
                raise TenureValidationError(
                    "Model was fitted without billing_cycle_col; cannot pass billing_cycle."
                )
            cycles = [None] * len(df)
        elif billing_cycle is not None:
            c = self._validate_cycle_label(billing_cycle)
            cycles = [c] * len(df)
            df[cyc_col] = c
        elif cyc_col in df.columns:
            if df[cyc_col].isna().any():
                raise TenureValidationError(f"profiles[{cyc_col!r}] contains null values.")
            cycles = [self._validate_cycle_label(v) for v in df[cyc_col].tolist()]
            df[cyc_col] = cycles
        elif len(self._cycle_levels) == 1:
            c = self._cycle_levels[0]
            cycles = [c] * len(df)
            df[cyc_col] = c
        else:
            raise TenureValidationError(
                f"Model was fitted with multiple billing cycles {self._cycle_levels}; "
                f"pass billing_cycle=... or include column {cyc_col!r} in profiles."
            )

        # Labels (matching CoxPH._profile_labels)
        if isinstance(df.index, pd.RangeIndex):
            label_cols = list(self._user_cov_cols)
            if cyc_col is not None and cyc_col not in label_cols:
                label_cols.append(cyc_col)
            if label_cols:
                labels = [
                    "|".join(f"{c}={df.iloc[i][c]}" for c in label_cols) for i in range(len(df))
                ]
            else:
                labels = [f"profile_{i}" for i in range(len(df))]
        else:
            labels = [str(x) for x in df.index]

        # Ensure unique labels if duplicate profiles share default index
        if len(set(labels)) < len(labels):
            labels = [f"{lbl}#{i}" for i, lbl in enumerate(labels)]

        return df, labels, cycles

    def _check_renewal_support(self, cycle: str) -> None:
        """Raise if renewal hazard for ``cycle`` cannot be predicted honestly."""
        if not self._has_renewal_term:
            raise TenureValidationError(
                "Model has no estimated renewal-opportunity effect (no renewal rows observed "
                "in training)."
            )
        if self.include_cycle_interactions and not self._cycle_observed_renewal.get(cycle, False):
            raise TenureValidationError(
                f"Cannot predict renewal hazard for billing_cycle={cycle!r}: no renewal "
                "opportunities for this cadence were observed in training. Either collect "
                "follow-up covering a renewal boundary or fit with "
                "include_cycle_interactions=False."
            )

    # --- Predictions ---------------------------------------------------------------------------

    def predict_hazard(
        self,
        profiles: Any = None,
        *,
        periods: Sequence[int] | None = None,
        billing_cycle: str | None = None,
        is_renewal_period: int | bool | None = None,
        exposure: float = 1.0,
    ) -> pd.DataFrame:
        """Predict per-period event hazard for one or more profiles.

        Args:
            profiles: DataFrame/dict of covariate profiles (or ``None`` when fitted without
                covariates).
            periods: Sequence of 1-indexed integer periods to evaluate (default: all observed
                training periods). For ``baseline="period"``, every requested period must have
                been observed in training.
            billing_cycle: Optional cadence override when fitted with ``billing_cycle_col``.
            is_renewal_period: ``0``/``False`` (off-cycle), ``1``/``True`` (renewal opportunity),
                or ``None`` (returns both supported components when renewals were modeled, else
                off-cycle only).
            exposure: Off-cycle exposure in ``(0, 1]`` (ignored on renewal rows, which always
                have point-in-time ``exposure = 1.0``).

        Returns:
            Tidy DataFrame with columns ``[profile, period, (billing_cycle), is_renewal_period,
            exposure, linear_predictor, hazard]``.
        """
        self._require_fitted()
        exp_val = float(exposure)
        if not np.isfinite(exp_val) or exp_val <= 0.0:
            raise TenureValidationError(f"exposure must be finite and > 0; got {exposure!r}.")

        df, labels, cycles = self._prepare_profiles(profiles, billing_cycle=billing_cycle)
        encoded_covs = self._encode_user_covariates(df)

        if periods is None:
            eval_periods = np.array(self._periods, dtype=int)
        else:
            eval_periods = np.atleast_1d(np.asarray(periods, dtype=int))
            if eval_periods.size == 0 or (eval_periods < 1).any():
                raise TenureValidationError(
                    "periods must be a non-empty sequence of integers >= 1."
                )
            if self.baseline == "period":
                unseen = sorted(set(eval_periods.tolist()) - set(self._periods))
                if unseen:
                    raise TenureValidationError(
                        f"baseline='period' cannot extrapolate to unobserved period(s) {unseen}; "
                        f"observed periods are {self._periods[0]}..{self._periods[-1]}."
                    )

        beta = self.params_.to_numpy(dtype=float)  # type: ignore[union-attr]
        out_rows: list[dict] = []

        for i, label in enumerate(labels):
            cyc = cycles[i]
            if is_renewal_period is None:
                if self._billing_cycle_col is not None and self._has_renewal_term:
                    ren_flags = [0]
                    if (
                        not self.include_cycle_interactions
                        or self._cycle_observed_renewal.get(cyc, False)  # type: ignore[arg-type]
                    ):
                        ren_flags.append(1)
                else:
                    ren_flags = [0]
            else:
                rf = int(bool(is_renewal_period))
                if rf == 1:
                    if self._billing_cycle_col is None:
                        raise TenureValidationError(
                            "is_renewal_period=1 requested on a model fitted without "
                            "billing_cycle_col."
                        )
                    self._check_renewal_support(cyc)  # type: ignore[arg-type]
                ren_flags = [rf]

            cov_row = encoded_covs.iloc[[i]] if self._encoded_cov_names else pd.DataFrame()
            for rf in ren_flags:
                m = len(eval_periods)
                ren_arr = np.full(m, rf, dtype=int)
                cyc_arr = np.full(m, cyc, dtype=object) if self._billing_cycle_col else None
                cov_rep = (
                    pd.concat([cov_row] * m, ignore_index=True)
                    if self._encoded_cov_names
                    else pd.DataFrame(index=range(m))
                )
                X_eval = self._build_feature_matrix(eval_periods, ren_arr, cyc_arr, cov_rep)
                eta = X_eval @ beta
                exp_row = np.ones(m, dtype=float) if rf == 1 else np.full(m, exp_val, dtype=float)
                haz = row_hazard(eta, exp_row, ren_arr, link=self.link)
                for j in range(m):
                    rec = {
                        "profile": label,
                        "period": int(eval_periods[j]),
                        "is_renewal_period": int(rf),
                        "exposure": float(exp_row[j]),
                        "linear_predictor": float(eta[j]),
                        "hazard": float(haz[j]),
                    }
                    if self._billing_cycle_col is not None:
                        rec["billing_cycle"] = cyc
                    out_rows.append(rec)

        cols = ["profile", "period"]
        if self._billing_cycle_col is not None:
            cols.append("billing_cycle")
        cols.extend(["is_renewal_period", "exposure", "linear_predictor", "hazard"])
        return pd.DataFrame(out_rows, columns=cols)

    def _resolve_profile_calendar(
        self,
        df: pd.DataFrame,
        row_idx: int,
        *,
        origin,
        cycle_anchor,
    ) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        """Resolve per-profile (origin_ts, anchor_ts) or (None, None) for nominal-grid curves."""
        # Origin resolution: explicit kwarg > df["origin"] > single common training origin > None
        orig_val = origin
        if orig_val is None and ORIGIN in df.columns:
            v = df.iloc[row_idx][ORIGIN]
            if not pd.isna(v):
                orig_val = v
        if orig_val is None and self._common_origin is not None:
            orig_val = self._common_origin
        origin_ts = pd.Timestamp(orig_val) if orig_val is not None else None

        # Anchor resolution: explicit kwarg > df[cycle_anchor_col] > df["cycle_anchor"] > origin_ts
        anc_val = cycle_anchor
        if anc_val is None:
            for col in dict.fromkeys(
                [c for c in (self._cycle_anchor_col, "cycle_anchor") if c is not None]
            ):
                if col in df.columns:
                    v = df.iloc[row_idx][col]
                    if not pd.isna(v):
                        anc_val = v
                        break
        if anc_val is not None:
            if origin_ts is None:
                raise TenureValidationError(
                    "Passing cycle_anchor on a staggered-origin model requires origin "
                    "(pass origin=... or include an 'origin' column in profiles) so the "
                    "renewal phase relative to tenure 0 is unambiguous."
                )
            anchor_ts = pd.Timestamp(anc_val)
        else:
            anchor_ts = origin_ts

        return origin_ts, anchor_ts

    def _parse_future_switches(
        self,
        future_schedule: Any,
        *,
        label: str,
        row_id: Any,
        origin_ts: pd.Timestamp | None,
        factor: float,
    ) -> list[tuple[float, pd.Timestamp | None, str]]:
        """Parse opt-in future cadence switches ``[(switch_tenure, switch_ts, new_cycle), ...]``.

        Accepts either a per-profile mapping keyed by profile label or customer ``id`` (values are
        ``(when, cycle)`` or a list of ``(when, cycle)`` pairs) or a shared sequence of
        ``(when, cycle)`` pairs applied to every profile. Returns an empty list when no switches
        apply to this profile.
        """
        if future_schedule is None:
            return []
        if self._billing_cycle_col is None:
            raise TenureValidationError(
                "future_schedule requires a model fitted with billing_cycle_col."
            )

        raw_entry: Any
        if isinstance(future_schedule, Mapping):
            if row_id is not None and row_id in future_schedule:
                raw_entry = future_schedule[row_id]
            elif label in future_schedule:
                raw_entry = future_schedule[label]
            else:
                return []
        else:
            raw_entry = future_schedule

        if raw_entry is None:
            return []
        # Single (when, cycle) pair vs sequence of pairs
        if (
            isinstance(raw_entry, tuple | list)
            and len(raw_entry) == 2
            and isinstance(raw_entry[1], str)
        ):
            pairs = [raw_entry]
        else:
            pairs = list(raw_entry)

        out: list[tuple[float, pd.Timestamp | None, str]] = []
        for item in pairs:
            if not (isinstance(item, tuple | list) and len(item) == 2):
                raise TenureValidationError(
                    "Each future_schedule entry must be a (when, billing_cycle) pair; "
                    f"got {item!r}."
                )
            when, new_cyc = item
            cyc_norm = self._validate_cycle_label(new_cyc)
            if isinstance(when, int | float | np.integer | np.floating):
                sw_t = float(when)
                if not np.isfinite(sw_t) or sw_t <= 0.0:
                    raise TenureValidationError(
                        f"future_schedule switch tenure must be finite and > 0; got {when!r}."
                    )
                sw_ts = (
                    (origin_ts + pd.to_timedelta(sw_t * factor, unit="D")).round("ms")
                    if origin_ts is not None
                    else None
                )
            else:
                if origin_ts is None:
                    raise TenureValidationError(
                        "Passing a calendar date in future_schedule requires origin "
                        "(pass origin=... or include an 'origin' column in profiles)."
                    )
                sw_ts = pd.Timestamp(when)
                sw_t = (sw_ts - origin_ts).total_seconds() / 86400.0 / factor
                if not np.isfinite(sw_t) or sw_t <= 0.0:
                    raise TenureValidationError(
                        f"future_schedule date {when!r} must be strictly after origin "
                        f"{origin_ts.date()}."
                    )
            out.append((sw_t, sw_ts, cyc_norm))

        out.sort(key=lambda x: x[0])
        for a, b in zip(out[:-1], out[1:], strict=True):
            if b[0] <= a[0] + 1e-9:
                raise TenureValidationError(
                    "future_schedule switch times for a profile must be strictly ascending."
                )
        return out

    def predict_survival(
        self,
        profiles: Any = None,
        *,
        billing_cycle: str | None = None,
        cycle_anchor: Any = None,
        origin: Any = None,
        horizon: float | None = None,
        future_schedule: Any = None,
    ) -> SurvivalFunction:
        """Predict per-profile survival curves as a standard ``SurvivalFunction``.

        Each curve starts at ``(t=0, S=1)`` and multiplies exact off-cycle period survival and
        point-in-time renewal-boundary jumps along the profile's calendar (or nominal) schedule,
        obeying the Canonical Renewal-Timestamp Rule.

        By default (``future_schedule=None``), each profile's as-of-prediction billing cadence is
        held constant going forward (no post-cutoff switch leakage). Pass ``future_schedule``
        (a ``(when, new_cycle)`` sequence or ``{profile_or_id: [(when, new_cycle), ...]}`` map)
        to evaluate an explicit known or assumed future cadence switch; each switch resets the
        renewal anchor to the switch date per DB-2.

        Curves carry point estimates only (``ci_lower == ci_upper == survival``), matching
        :class:`CoxPH` and :class:`ParametricSurvival`. ``support_end`` on each ``GroupCurve``
        honors TNR005: it never fabricates tails past the observed training periods, the cadence's
        observed tenure support, or an unobserved cadence-renewal cell.
        """
        self._require_fitted()
        df, labels, cycles = self._prepare_profiles(profiles, billing_cycle=billing_cycle)
        encoded_covs = self._encode_user_covariates(df)
        beta = self.params_.to_numpy(dtype=float)  # type: ignore[union-attr]
        factor = unit_factor(self._design.time_unit)
        step_nominal = unit_factor(self.base_period) / factor
        req_horizon = float(horizon) if horizon is not None else None
        if req_horizon is not None and (not np.isfinite(req_horizon) or req_horizon <= 0.0):
            raise TenureValidationError(f"horizon must be finite and > 0; got {horizon!r}.")

        curves: dict[str, GroupCurve] = {}
        for i, label in enumerate(labels):
            cyc = cycles[i]
            origin_ts, anchor_ts = self._resolve_profile_calendar(
                df, i, origin=origin, cycle_anchor=cycle_anchor
            )
            row_id = df.iloc[i]["id"] if "id" in df.columns else None
            switches = self._parse_future_switches(
                future_schedule,
                label=label,
                row_id=row_id,
                origin_ts=origin_ts,
                factor=factor,
            )

            # Determine per-cadence or pooled support (across all cadences visited by the profile)
            visited_cycles = [cyc, *(s[2] for s in switches)] if cyc is not None else []
            if cyc is not None and cyc in self._cycle_support:
                risk_times, n_at_risk, last_event_time, max_exit = self._cycle_support[cyc]
                for vc in visited_cycles[1:]:
                    if vc in self._cycle_support:
                        max_exit = min(max_exit, self._cycle_support[vc][3])
            else:
                risk_times, n_at_risk, last_event_time, max_exit = self._support  # type: ignore[misc]

            # Max number of periods to step through (never extrapolate baseline='period').
            max_k = self._max_period
            for vc in visited_cycles:
                if vc in self._cycle_max_period:
                    max_k = min(max_k, self._cycle_max_period[vc])
            if self.baseline != "period" and req_horizon is not None:
                # Allow evaluating smooth baseline up to min(requested, cohort max_exit)
                cap_t = min(req_horizon, max_exit)
                max_k = max(max_k, int(np.ceil(cap_t / step_nominal)))
                max_k = min(max_k, max(int(np.ceil(max_exit / step_nominal)), 1))

            # Build period boundaries (exact calendar dates if origin_ts is known, else nominal).
            if origin_ts is not None:
                bounds_ts = [
                    _period_boundary(origin_ts, k, self.base_period) for k in range(max_k + 1)
                ]
                bounds_t = [(ts - origin_ts).total_seconds() / 86400.0 / factor for ts in bounds_ts]
            else:
                bounds_ts = None
                bounds_t = [k * step_nominal for k in range(max_k + 1)]

            # Contiguous constant-cadence segments: (seg_start_t, seg_end_t, seg_cyc, seg_anchor_ts)
            t_end_max = bounds_t[-1]
            segments: list[tuple[float, float, str | None, pd.Timestamp | None]] = []
            cur_seg_t = 0.0
            cur_seg_cyc = cyc
            cur_seg_anc = anchor_ts
            for sw_t, sw_ts, new_cyc in switches:
                if sw_t >= t_end_max - 1e-9:
                    break
                segments.append((cur_seg_t, sw_t, cur_seg_cyc, cur_seg_anc))
                cur_seg_t = sw_t
                cur_seg_cyc = new_cyc
                cur_seg_anc = sw_ts
            segments.append((cur_seg_t, t_end_max, cur_seg_cyc, cur_seg_anc))

            # Scheduled renewals & payment times per segment (Canonical Renewal-Timestamp Rule)
            renewal_events_sched: list[tuple[float, str]] = []
            payment_tenures: list[float] | None = [] if cyc is not None else None
            for seg_idx, (s_lo, s_hi, s_cyc, s_anc) in enumerate(segments):
                if s_cyc is None:
                    continue
                c_mo = int(self._cycle_months_map.get(s_cyc, DEFAULT_CYCLE_MONTHS.get(s_cyc, 0)))
                if c_mo <= 0:
                    continue
                if origin_ts is not None and s_anc is not None:
                    win_lo_ts = (origin_ts + pd.to_timedelta(s_lo * factor, unit="D")).round("ms")
                    win_hi_ts = (origin_ts + pd.to_timedelta(s_hi * factor, unit="D")).round("ms")
                    r_dates = renewal_dates_in_window(
                        s_anc, c_mo, win_lo_ts, win_hi_ts, include_start=False, include_end=True
                    )
                    for r in r_dates:
                        rt = (r - origin_ts).total_seconds() / 86400.0 / factor
                        renewal_events_sched.append((rt, s_cyc))
                    p_dates = renewal_dates_in_window(
                        s_anc,
                        c_mo,
                        win_lo_ts,
                        win_hi_ts,
                        include_start=(seg_idx == 0),
                        include_end=True,
                    )
                    if payment_tenures is not None:
                        payment_tenures.extend(
                            (r - origin_ts).total_seconds() / 86400.0 / factor for r in p_dates
                        )
                else:
                    cycle_step = c_mo * (unit_factor("month") / factor)
                    if seg_idx == 0 and payment_tenures is not None:
                        payment_tenures.append(0.0)
                    m_idx = 1
                    while s_lo + m_idx * cycle_step <= s_hi + 1e-9:
                        rt = s_lo + m_idx * cycle_step
                        renewal_events_sched.append((rt, s_cyc))
                        if payment_tenures is not None:
                            payment_tenures.append(rt)
                        m_idx += 1

            c_months = (
                int(self._cycle_months_map.get(cyc, DEFAULT_CYCLE_MONTHS.get(cyc, 0)))
                if cyc is not None
                else 0
            )

            # Evaluate per-period off-cycle & renewal linear predictors per visited cadence
            ks = np.arange(1, max_k + 1, dtype=int)
            if self.baseline == "period":
                valid_mask = np.isin(ks, self._periods)
                if not valid_mask.all():
                    first_gap = int(np.where(~valid_mask)[0][0])
                    ks = ks[:first_gap]
                    max_k = len(ks)
                    bounds_t = bounds_t[: max_k + 1]

            cov_row = encoded_covs.iloc[[i]] if self._encoded_cov_names else pd.DataFrame()
            cov_rep = (
                pd.concat([cov_row] * len(ks), ignore_index=True)
                if (self._encoded_cov_names and len(ks) > 0)
                else pd.DataFrame(index=range(len(ks)))
            )

            eta_off_by_cyc: dict[str | None, np.ndarray] = {}
            h_ren_by_cyc: dict[str | None, np.ndarray] = {}
            unobs_ren_by_cyc: dict[str | None, bool] = {}
            for vc in dict.fromkeys(visited_cycles or [None]):
                ren_sup = (
                    self._billing_cycle_col is not None
                    and self._has_renewal_term
                    and (
                        not self.include_cycle_interactions
                        or self._cycle_observed_renewal.get(vc, False)  # type: ignore[arg-type]
                    )
                )
                unobs_ren_by_cyc[vc] = (
                    self._billing_cycle_col is not None
                    and self._has_renewal_term
                    and self.include_cycle_interactions
                    and not self._cycle_observed_renewal.get(vc, False)  # type: ignore[arg-type]
                )
                if len(ks) > 0:
                    cyc_arr = (
                        np.full(len(ks), vc, dtype=object) if self._billing_cycle_col else None
                    )
                    X_off = self._build_feature_matrix(
                        ks, np.zeros(len(ks), dtype=int), cyc_arr, cov_rep
                    )
                    eta_off_by_cyc[vc] = X_off @ beta
                    if ren_sup:
                        X_ren = self._build_feature_matrix(
                            ks, np.ones(len(ks), dtype=int), cyc_arr, cov_rep
                        )
                        eta_ren = X_ren @ beta
                        h_ren_by_cyc[vc] = row_hazard(
                            eta_ren, np.ones(len(ks)), np.ones(len(ks), dtype=int), link=self.link
                        )
                    else:
                        h_ren_by_cyc[vc] = np.zeros(len(ks), dtype=float)
                else:
                    eta_off_by_cyc[vc] = np.empty(0, dtype=float)
                    h_ren_by_cyc[vc] = np.empty(0, dtype=float)

            # Step along periods & constant-cadence sub-segments with exact mid-period jumps.
            times_list = [0.0]
            surv_list = [1.0]
            s_cur = 1.0
            support_end = min(bounds_t[-1], max_exit) if max_exit > 0.0 else bounds_t[-1]
            stopped_by_unsupported = False
            stopped_cyc: str | None = cyc

            for idx_k, _k in enumerate(ks):
                t_lo = bounds_t[idx_k]
                t_hi = bounds_t[idx_k + 1]
                dt = t_hi - t_lo
                if dt <= 0.0:
                    continue

                # Sub-segments of (t_lo, t_hi] overlapping each cadence segment
                for s_lo, s_hi, s_cyc, _s_anc in segments:
                    sub_lo = max(t_lo, s_lo)
                    sub_hi = min(t_hi, s_hi)
                    if sub_hi <= sub_lo + 1e-9:
                        continue
                    eta_off_k = eta_off_by_cyc[s_cyc][idx_k]
                    h_ren_k = float(h_ren_by_cyc[s_cyc][idx_k])
                    r_in_sub = sorted(
                        rt
                        for rt, rc in renewal_events_sched
                        if rc == s_cyc and (sub_lo + 1e-9) < rt <= (sub_hi + 1e-9)
                    )

                    if unobs_ren_by_cyc[s_cyc] and r_in_sub:
                        first_r = r_in_sub[0]
                        if first_r > sub_lo + 1e-9:
                            e_pre = min(max((first_r - sub_lo) / dt, 0.0), 1.0)
                            h_pre = float(
                                row_hazard(
                                    np.array([eta_off_k]),
                                    np.array([e_pre]),
                                    np.array([0]),
                                    link=self.link,
                                )[0]
                            )
                            s_cur *= 1.0 - h_pre
                            t_cap = first_r - 1e-6
                            times_list.append(t_cap)
                            surv_list.append(s_cur)
                            support_end = min(support_end, t_cap)
                        else:
                            support_end = min(support_end, max(sub_lo - 1e-6, 0.0))
                        stopped_by_unsupported = True
                        stopped_cyc = s_cyc
                        break

                    cur_t = sub_lo
                    for rt in r_in_sub:
                        rt_clamped = min(rt, sub_hi)
                        e_seg = (rt_clamped - cur_t) / dt
                        if e_seg > 1e-12:
                            h_seg = float(
                                row_hazard(
                                    np.array([eta_off_k]),
                                    np.array([e_seg]),
                                    np.array([0]),
                                    link=self.link,
                                )[0]
                            )
                            s_cur *= 1.0 - h_seg
                        s_cur *= 1.0 - h_ren_k
                        if rt_clamped > times_list[-1] + 1e-9:
                            times_list.append(rt_clamped)
                            surv_list.append(s_cur)
                        else:
                            surv_list[-1] = s_cur
                        cur_t = rt_clamped

                    if sub_hi > cur_t + 1e-9:
                        e_rem = (sub_hi - cur_t) / dt
                        h_rem = float(
                            row_hazard(
                                np.array([eta_off_k]),
                                np.array([e_rem]),
                                np.array([0]),
                                link=self.link,
                            )[0]
                        )
                        s_cur *= 1.0 - h_rem
                        if sub_hi > times_list[-1] + 1e-9:
                            times_list.append(sub_hi)
                            surv_list.append(s_cur)
                        else:
                            surv_list[-1] = s_cur

                if stopped_by_unsupported:
                    break

            if stopped_by_unsupported:
                if len(times_list) <= 1:
                    raise TenureValidationError(
                        f"Cannot predict survival for billing_cycle={stopped_cyc!r}: its first "
                        "scheduled renewal precedes any supported period and no renewal "
                        "opportunities for this cadence were observed in training."
                    )
                if req_horizon is not None and req_horizon > support_end:
                    warnings.warn(
                        f"Profile {label!r} (billing_cycle={stopped_cyc!r}) has no observed "
                        f"renewal opportunities in training; capping support_end at "
                        f"{support_end:.2f} {self._design.time_unit}(s) before the first "
                        "unobserved renewal.",
                        stacklevel=2,
                    )

            times_arr = np.asarray(times_list, dtype=float)
            surv_arr = np.clip(np.asarray(surv_list, dtype=float), 0.0, 1.0)
            below = np.where(surv_arr <= 0.5)[0]
            median = float(times_arr[below[0]]) if below.size else float("inf")

            curves[label] = GroupCurve(
                times=times_arr,
                survival=surv_arr,
                ci_lower=surv_arr.copy(),
                ci_upper=surv_arr.copy(),
                median=median,
                risk_times=risk_times,
                n_at_risk=n_at_risk,
                last_event_time=last_event_time,
                support_end=float(max(support_end, 0.0)),
                billing_cycle=cyc if not switches else None,
                cycle_months=c_months if (c_months > 0 and not switches) else None,
                payment_times=(
                    np.asarray(sorted(set(payment_tenures)), dtype=float)
                    if payment_tenures is not None
                    else None
                ),
            )

        return SurvivalFunction(curves, time_unit=self._design.time_unit)

    def profile_grid(self, vary: str) -> pd.DataFrame:
        """Profiles varying one categorical covariate (or ``billing_cycle_col``) over its levels.

        Other covariates sit at their training mean (numeric) or baseline level (categorical),
        matching :meth:`CoxPH.profile_grid`.
        """
        self._require_fitted()
        table = self._design.derive()
        mappings = self._design.covariate_mappings
        is_cyc = self._billing_cycle_col is not None and vary == self._billing_cycle_col
        if not is_cyc:
            if vary not in mappings:
                allowed = list(mappings) + (
                    [self._billing_cycle_col] if self._billing_cycle_col else []
                )
                raise TenureValidationError(
                    f"{vary!r} is not a covariate_col or billing_cycle_col; got {allowed}."
                )
            if mappings[vary]["kind"] != "categorical":
                raise TenureValidationError(
                    f"profile_grid varies categorical covariates only; {vary!r} is numeric."
                )

        base: dict = {
            col: (
                float(pd.to_numeric(table[col]).mean()) if m["kind"] == "numeric" else m["baseline"]
            )
            for col, m in mappings.items()
            if col != self._billing_cycle_col
        }
        if self._billing_cycle_col is not None:
            base[self._billing_cycle_col] = self._cycle_baseline

        levels = self._cycle_levels if is_cyc else mappings[vary]["levels"]
        rows = [{**base, vary: level} for level in levels]
        return pd.DataFrame(rows, index=[str(level) for level in levels])

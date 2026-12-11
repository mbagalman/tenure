"""Independent oracle and edge-case tests for DiscreteHazard (T-20)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import tenure
from tenure import (
    DiscreteHazard,
    KaplanMeier,
    StudyDesign,
    TenureValidationError,
    retention_at,
    rmst,
    summarize,
    survival_weighted_ltv,
)
from tenure.estimators._person_period import discrete_log_likelihood, expand_person_period
from tenure.estimators.discrete_hazard import _score_and_weight


def _aligned_delayed_entry_design() -> tuple[StudyDesign, pd.Timestamp]:
    """12-customer cohort with aligned monthly boundaries and delayed entry at months 1 & 2."""
    base = pd.Timestamp("2024-01-01")
    specs = [
        # (entry_m, exit_m, event)
        (0, 1, 1),
        (0, 1, 1),
        (0, 2, 1),
        (0, 2, 0),
        (0, 3, 1),
        (0, 4, 0),
        (0, 4, 1),
        (1, 2, 1),
        (1, 3, 0),
        (1, 4, 1),
        (2, 3, 1),
        (2, 4, 0),
    ]
    rows = [
        {
            "id": idx,
            "origin": base,
            "entry": base + pd.DateOffset(months=e_m),
            "exit": base + pd.DateOffset(months=x_m),
            "status": "churn" if ev else "active",
        }
        for idx, (e_m, x_m, ev) in enumerate(specs)
    ]
    design = StudyDesign.from_status(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=base + pd.DateOffset(months=4),
        entry_col="entry",
    )
    return design, base


def _partial_exposure_mixed_design(*, score_scale: float = 1.0) -> StudyDesign:
    """Small mixed-cadence cohort with delayed entry, partial exposures, covariates, and both
    renewal-boundary and off-cycle churns -- designed for exact BFGS oracle verification."""
    rows = [
        # Monthly accounts with staggered entry, renewal churns, off-cycle churns, mid-month cens
        ("m1", "2024-01-01", "2024-01-01", "2024-02-01", "churn", "monthly", "basic", 0.2),
        ("m2", "2024-01-01", "2024-01-01", "2024-02-14", "churn", "monthly", "pro", 1.1),
        ("m3", "2024-01-01", "2024-01-16", "2024-03-01", "churn", "monthly", "basic", -0.5),
        ("m4", "2024-01-01", "2024-01-01", "2024-03-18", "churn", "monthly", "pro", 0.7),
        ("m5", "2024-01-01", "2024-01-10", "2024-04-01", "active", "monthly", "basic", -0.8),
        ("m6", "2024-01-01", "2024-01-01", "2024-03-20", "active", "monthly", "pro", 0.4),
        ("m7", "2024-01-01", "2024-02-05", "2024-04-01", "churn", "monthly", "basic", 1.5),
        ("m8", "2024-01-01", "2024-01-01", "2024-04-01", "active", "monthly", "pro", -1.2),
        # Quarterly accounts (renewal at month 3 = 2024-04-01)
        ("q1", "2024-01-01", "2024-01-01", "2024-04-01", "churn", "quarterly", "basic", 0.9),
        ("q2", "2024-01-01", "2024-01-01", "2024-02-18", "churn", "quarterly", "pro", 1.4),
        ("q3", "2024-01-01", "2024-01-12", "2024-04-01", "churn", "quarterly", "pro", 0.3),
        ("q4", "2024-01-01", "2024-01-01", "2024-04-01", "active", "quarterly", "basic", -0.6),
        ("q5", "2024-01-01", "2024-02-01", "2024-04-01", "active", "quarterly", "pro", -0.2),
        ("q6", "2024-01-01", "2024-01-01", "2024-03-15", "churn", "quarterly", "basic", 0.6),
    ]
    df = pd.DataFrame(
        rows,
        columns=["id", "origin", "entry", "exit", "status", "billing_cycle", "plan", "score"],
    )
    df["score"] *= score_scale
    return StudyDesign.from_status(
        df,
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of="2024-04-01",
        entry_col="entry",
        billing_cycle_col="billing_cycle",
        covariate_cols=["plan", "score"],
    )


def _simulate_mixed_cadence_dgp(
    *,
    seed: int,
    n_per_cycle: int = 700,
    h_off: float = 0.012,
    h_ren: dict[str, float] | None = None,
    beta_promo: float = 0.5,
    delayed_entry: bool = False,
) -> StudyDesign:
    """Simulate a mixed-cadence (monthly, quarterly, annual) subscription cohort under the exact
    cloglog discrete-time DGP with off-cycle churn and optional delayed entry."""
    rng = np.random.default_rng(seed)
    h_ren = h_ren or {"monthly": 0.06, "quarterly": 0.14, "annual": 0.28}
    cycle_months = {"monthly": 1, "quarterly": 3, "annual": 12}

    # Exact cloglog base rates: 1 - exp(-exp(eta)) = h  =>  lambda = -log(1 - h)
    lam_off = -np.log(1.0 - h_off)
    lam_ren = {c: -np.log(1.0 - h) for c, h in h_ren.items()}

    n_months = 18
    snapshot = pd.Timestamp("2025-07-01")
    window_start = pd.Timestamp("2024-04-01") if delayed_entry else None

    rows = []
    cid = 0
    for cyc, c_m in cycle_months.items():
        for _ in range(n_per_cycle):
            cid += 1
            origin = pd.Timestamp("2024-01-01")
            promo = int(rng.random() < 0.45)
            mult = float(np.exp(beta_promo * promo))

            churn_date = pd.NaT
            for m in range(1, n_months + 1):
                b_lo = origin + pd.DateOffset(months=m - 1)
                b_hi = origin + pd.DateOffset(months=m)
                # Off-cycle churn during (b_lo, b_hi): continuous exponential within the month
                p_off = -np.expm1(-lam_off * mult)
                if rng.random() < p_off:
                    # Place strictly interior (avoiding renewal tolerance window around boundaries)
                    frac = float(rng.uniform(0.25, 0.75))
                    days = (b_hi - b_lo).days * frac
                    churn_date = b_lo + pd.to_timedelta(max(round(days), 5), unit="D")
                    break
                # Renewal churn at b_hi if m is a multiple of c_m
                if m % c_m == 0:
                    p_ren = -np.expm1(-lam_ren[cyc] * mult)
                    if rng.random() < p_ren:
                        churn_date = b_hi
                        break

            # Under delayed entry (window cut), pre-window churners are unobserved
            if window_start is not None and pd.notna(churn_date) and churn_date <= window_start:
                continue

            rows.append(
                {
                    "id": cid,
                    "origin": origin,
                    "churn_date": churn_date,
                    "billing_cycle": cyc,
                    "promo": promo,
                }
            )

    df = pd.DataFrame(rows)
    return StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn_date",
        active_as_of=snapshot,
        analysis_start=window_start,
        event_observed_from=window_start,
        billing_cycle_col="billing_cycle",
        covariate_cols=["promo"],
    )


# --- 1. Analytic score & Hessian verification ----------------------------------------------------


@pytest.mark.parametrize("link", ["cloglog", "logit"])
def test_analytic_score_and_hessian_match_finite_differences(link: str):
    """Exact analytic d ell / d eta and -d^2 ell / d eta^2 match central differences across
    extreme eta and partial exposure regimes, and curvature is strictly positive everywhere."""
    etas = np.array([-25.0, -8.0, -4.0, -1.5, 0.0, 1.2, 4.0, 12.0])
    exps = np.array([0.002, 0.08, 0.37, 0.73, 1.0])
    eps = 1e-5

    for y_val in (0.0, 1.0):
        grid_eta, grid_e = np.meshgrid(etas, exps, indexing="ij")
        eta_flat = grid_eta.ravel()
        e_flat = grid_e.ravel()
        y_flat = np.full_like(eta_flat, y_val)
        ren_flat = np.zeros_like(eta_flat, dtype=int)

        u, w = _score_and_weight(y_flat, eta_flat, e_flat, link=link)
        assert np.isfinite(u).all()
        assert np.isfinite(w).all()
        assert (w >= 0.0).all()

        # Verify against per-element central differences of discrete_log_likelihood
        for k in range(len(eta_flat)):
            ev_k = np.array([y_flat[k]])
            e_k = np.array([e_flat[k]])
            r_k = np.array([ren_flat[k]])
            eta_k = eta_flat[k]

            f0 = discrete_log_likelihood(ev_k, np.array([eta_k]), e_k, r_k, link=link)
            fp = discrete_log_likelihood(ev_k, np.array([eta_k + eps]), e_k, r_k, link=link)
            fm = discrete_log_likelihood(ev_k, np.array([eta_k - eps]), e_k, r_k, link=link)
            if not (np.isfinite(f0) and np.isfinite(fp) and np.isfinite(fm)):
                continue
            u_fd = (fp - fm) / (2.0 * eps)
            np.testing.assert_allclose(u[k], u_fd, rtol=1e-5, atol=1e-7)

            # Differentiate analytic score u via central difference to avoid O(eps_mach / eps^2)
            # cancellation in second finite differences of log-likelihood.
            up, _ = _score_and_weight(ev_k, np.array([eta_k + eps]), e_k, link=link)
            um, _ = _score_and_weight(ev_k, np.array([eta_k - eps]), e_k, link=link)
            w_fd = -(up[0] - um[0]) / (2.0 * eps)
            np.testing.assert_allclose(w[k], w_fd, rtol=1e-5, atol=1e-8)


# --- 2. Saturated period-only oracle vs delayed-entry Kaplan-Meier -------------------------------


@pytest.mark.parametrize("link", ["logit", "cloglog"])
def test_saturated_period_only_matches_delayed_entry_km_to_1e9(link: str):
    """T-20 oracle: saturated period-only fit on aligned full periods matches delayed-entry KM
    at every period boundary to atol=1e-9, and downstream retention/RMST/LTV agree."""
    design, base = _aligned_delayed_entry_design()
    model = DiscreteHazard(link=link, penalizer=0.0, base_period="month", baseline="period").fit(
        design
    )
    assert model.converged_
    sf_disc = model.predict_survival()
    km = KaplanMeier().fit(design)

    km_times = [(base + pd.DateOffset(months=k) - base).days for k in (1, 2, 3, 4)]
    s_disc = sf_disc.survival_at(km_times)["survival"].to_numpy(dtype=float)
    s_km = km.survival_at(km_times)["survival"].to_numpy(dtype=float)
    np.testing.assert_allclose(s_disc, s_km, atol=1e-9)

    # Downstream business outputs match KM identically
    ret_disc = retention_at(sf_disc, horizons=km_times)["retention"].to_numpy(dtype=float)
    ret_km = retention_at(km, horizons=km_times)["retention"].to_numpy(dtype=float)
    np.testing.assert_allclose(ret_disc, ret_km, atol=1e-9)

    rmst_disc = rmst(sf_disc, horizon=121.0, min_at_risk=1)["rmst"].iloc[0]
    rmst_km = rmst(km, horizon=121.0, min_at_risk=1)["rmst"].iloc[0]
    np.testing.assert_allclose(rmst_disc, rmst_km, atol=1e-9)

    ltv_disc = survival_weighted_ltv(sf_disc, period_margin=20.0, horizon=121.0, min_at_risk=1)[
        "ltv"
    ].iloc[0]
    ltv_km = survival_weighted_ltv(km, period_margin=20.0, horizon=121.0, min_at_risk=1)[
        "ltv"
    ].iloc[0]
    np.testing.assert_allclose(ltv_disc, ltv_km, atol=1e-8)


# --- 3. Partial-exposure exact likelihood & BFGS oracle ------------------------------------------


@pytest.mark.parametrize("link", ["cloglog", "logit"])
@pytest.mark.parametrize("penalizer", [0.0, 0.05])
def test_partial_exposure_matches_bfgs_and_hand_likelihood(link: str, penalizer: float):
    """T-20 oracle: on partial-exposure mixed-cadence data with covariates, Newton-IRLS matches
    independent black-box scipy.optimize.minimize (BFGS) to rtol=1e-7 for params, LL, and SEs."""
    design = _partial_exposure_mixed_design()
    model = DiscreteHazard(
        link=link,
        penalizer=penalizer,
        base_period="month",
        baseline="constant",
        renewal_tolerance=2.0,
    ).fit(design)
    assert model.converged_

    # Independently rebuild X and optimize exact likelihood via BFGS with central-diff gradient
    pp = expand_person_period(design, base_period="month", renewal_tolerance=2.0).table
    y = pp["event"].to_numpy(dtype=float)
    exp = pp["exposure"].to_numpy(dtype=float)
    ren = pp["is_renewal_period"].to_numpy(dtype=int)
    cyc = pp["billing_cycle"].astype(str).to_numpy()
    plan_pro = (pp["plan"].astype(str).to_numpy() == "pro").astype(float)
    score = pp["score"].to_numpy(dtype=float)

    # Column order: intercept, is_renewal_period, billing_cycle_quarterly,
    #               is_renewal_period:billing_cycle_quarterly, plan_pro, score
    X = np.column_stack(
        [
            np.ones(len(pp)),
            ren.astype(float),
            (cyc == "quarterly").astype(float),
            (ren * (cyc == "quarterly")).astype(float),
            plan_pro,
            score,
        ]
    )
    assert list(model.params_.index) == [
        "intercept",
        "is_renewal_period",
        "billing_cycle_quarterly",
        "is_renewal_period:billing_cycle_quarterly",
        "plan_pro",
        "score",
    ]

    e_eff = np.where(ren == 1, 1.0, exp)
    p_bar = float(np.clip(y.sum() / e_eff.sum(), 1e-6, 1.0 - 1e-6))
    eta_0 = (
        float(np.log(-np.log1p(-p_bar)))
        if link == "cloglog"
        else float(np.log(p_bar / (1.0 - p_bar)))
    )
    prior = np.zeros(X.shape[1])
    prior[0] = eta_0

    def _obj(beta: np.ndarray) -> float:
        ll = discrete_log_likelihood(y, X @ beta, exp, ren, link=link)
        diff = beta - prior
        return -ll + 0.5 * penalizer * float(diff @ diff)

    eps = 1e-5

    def _grad(beta: np.ndarray) -> np.ndarray:
        g = np.empty_like(beta)
        for j in range(len(beta)):
            step = np.zeros_like(beta)
            step[j] = eps
            g[j] = (_obj(beta + step) - _obj(beta - step)) / (2.0 * eps)
        return g

    res = minimize(
        _obj, x0=prior.copy(), jac=_grad, method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-8}
    )
    assert res.success, f"L-BFGS-B failed: {res.message}"

    np.testing.assert_allclose(model.params_.to_numpy(), res.x, rtol=1e-7, atol=1e-7)
    ll_oracle = discrete_log_likelihood(y, X @ res.x, exp, ren, link=link)
    np.testing.assert_allclose(model.log_likelihood_, ll_oracle, rtol=1e-9, atol=1e-9)

    # Independent numerical Hessian at res.x (use eps_h=1e-4 to avoid 1/eps^2 roundoff) -> SEs
    p = len(res.x)
    eps_h = 1e-4
    H_num = np.zeros((p, p))
    for j in range(p):
        step = np.zeros(p)
        step[j] = eps_h
        H_num[:, j] = (_grad(res.x + step) - _grad(res.x - step)) / (2.0 * eps_h)
    H_num = 0.5 * (H_num + H_num.T)
    se_oracle = np.sqrt(np.diag(np.linalg.inv(H_num)))
    np.testing.assert_allclose(model.summary["se"].to_numpy(), se_oracle, rtol=1e-4, atol=1e-5)
    assert list(model.summary.columns) == [
        "covariate",
        "coef",
        "se",
        "z",
        "p_value",
        "coef_ci_lower",
        "coef_ci_upper",
        "exp_coef",
        "exp_coef_ci_lower",
        "exp_coef_ci_upper",
    ]
    assert np.isfinite(model.summary.drop(columns=["covariate"]).to_numpy()).all()
    np.testing.assert_allclose(
        model.summary["exp_coef_ci_lower"].to_numpy(),
        np.exp(model.summary["coef_ci_lower"].to_numpy()),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.summary["exp_coef_ci_upper"].to_numpy(),
        np.exp(model.summary["coef_ci_upper"].to_numpy()),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("score_scale", "penalizer", "max_iter"),
    [
        (1e-5, 1e-5, 100),
        (1e-5, 1e-6, 100),
        (2e-3, 1e-7, 150),
    ],
    ids=["finite_ci", "overflow_ci", "extreme_coef"],
)
def test_summary_exponentiates_extreme_confidence_bounds(
    score_scale: float, penalizer: float, max_iter: int
) -> None:
    design = _partial_exposure_mixed_design(score_scale=score_scale)
    model = DiscreteHazard(penalizer=penalizer, max_iter=max_iter).fit(design)
    score = model.summary.set_index("covariate").loc["score"]
    coef_vals = score[["coef", "coef_ci_lower", "coef_ci_upper"]].to_numpy(dtype=float)
    ratio_vals = score[["exp_coef", "exp_coef_ci_lower", "exp_coef_ci_upper"]].to_numpy(dtype=float)

    if score_scale == 2e-3:
        assert abs(coef_vals[0]) > 500.0
    else:
        assert coef_vals[1] < -500.0
        assert coef_vals[2] > 500.0
    with np.errstate(over="ignore", under="ignore"):
        expected = np.exp(coef_vals)
    np.testing.assert_allclose(ratio_vals, expected, rtol=1e-12, atol=0.0)
    assert ratio_vals[1] <= ratio_vals[0] <= ratio_vals[2]


# --- 4. Degeneracy contract: rank deficiency, complete separation, unsupported cells -------------


def test_rank_deficient_covariates_raise_unpenalized_and_stabilize_with_penalizer():
    """Collinear or constant covariates raise TenureValidationError when penalizer=0 and converge
    cleanly with finite SEs when penalizer > 0."""
    design, _ = _aligned_delayed_entry_design()
    raw = design.canonical.copy()
    raw["x1"] = np.linspace(0.0, 1.0, len(raw))
    raw["x2"] = 2.0 * raw["x1"]  # exact linear dependence
    raw["const"] = 1.0
    d_col = StudyDesign.from_status(
        pd.DataFrame(
            {
                "id": raw["id"],
                "origin": raw["origin"],
                "entry": raw["origin"] + pd.to_timedelta(raw["entry_tenure"], unit="D"),
                "exit": raw["origin"] + pd.to_timedelta(raw["exit_tenure"], unit="D"),
                "status": np.where(raw["event"] == 1, "churn", "active"),
                "x1": raw["x1"],
                "x2": raw["x2"],
                "const": raw["const"],
            }
        ),
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=pd.Timestamp("2024-05-01"),
        entry_col="entry",
        covariate_cols=["x1", "x2", "const"],
    )

    with pytest.raises(TenureValidationError, match="rank-deficient"):
        DiscreteHazard(penalizer=0.0, baseline="constant").fit(d_col)

    m_reg = DiscreteHazard(penalizer=0.05, baseline="constant").fit(d_col)
    assert m_reg.converged_
    assert np.isfinite(m_reg.summary["se"].to_numpy()).all()
    assert (m_reg.summary["se"].to_numpy() > 0.0).all()


def test_complete_separation_zero_event_period_and_covariate_cell():
    """Zero-event period and zero-event categorical level raise cleanly when penalizer=0 and
    stabilize with finite SEs when penalizer > 0."""
    base = pd.Timestamp("2024-01-01")
    # Period 2 has 0 events; plan='vip' has 0 events
    rows = [
        ("c1", base, base + pd.DateOffset(months=1), "churn", "std"),
        ("c2", base, base + pd.DateOffset(months=3), "churn", "std"),
        ("c3", base, base + pd.DateOffset(months=3), "active", "std"),
        ("c4", base, base + pd.DateOffset(months=3), "active", "vip"),
        ("c5", base, base + pd.DateOffset(months=3), "active", "vip"),
    ]
    d_sep = StudyDesign.from_status(
        pd.DataFrame(rows, columns=["id", "origin", "exit", "status", "plan"]),
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=base + pd.DateOffset(months=3),
        covariate_cols=["plan"],
    )

    with pytest.raises(TenureValidationError, match="Complete separation"):
        DiscreteHazard(penalizer=0.0, baseline="period").fit(d_sep)

    with pytest.raises(TenureValidationError, match="Complete separation"):
        DiscreteHazard(penalizer=0.0, baseline="constant").fit(d_sep)

    m_reg = DiscreteHazard(penalizer=0.05, baseline="period").fit(d_sep)
    assert m_reg.converged_
    assert np.isfinite(m_reg.summary[["coef", "se", "p_value"]].to_numpy()).all()
    # Period 2 had 0 events -> its predicted hazard must be strictly below periods with events
    haz = m_reg.predict_hazard(pd.DataFrame({"plan": ["std"]}))
    h_by_p = dict(zip(haz["period"], haz["hazard"], strict=True))
    assert h_by_p[2] < h_by_p[1]


def test_continuous_covariate_complete_separation_raises_unpenalized():
    """Continuous-covariate separation (all y=1 have x>0, all y=0 have x<0) is caught by solver."""
    base = pd.Timestamp("2024-01-01")
    rows = [
        ("c1", base, base + pd.DateOffset(months=1), "churn", 2.0),
        ("c2", base, base + pd.DateOffset(months=1), "churn", 3.0),
        ("c3", base, base + pd.DateOffset(months=1), "churn", 4.0),
        ("c4", base, base + pd.DateOffset(months=1), "active", -2.0),
        ("c5", base, base + pd.DateOffset(months=1), "active", -3.0),
        ("c6", base, base + pd.DateOffset(months=1), "active", -4.0),
    ]
    d = StudyDesign.from_status(
        pd.DataFrame(rows, columns=["id", "origin", "exit", "status", "x"]),
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=base + pd.DateOffset(months=1),
        covariate_cols=["x"],
    )
    with pytest.raises(TenureValidationError, match="separation|singular"):
        DiscreteHazard(penalizer=0.0, baseline="constant").fit(d)

    m_reg = DiscreteHazard(penalizer=0.05, baseline="constant").fit(d)
    assert m_reg.converged_
    assert m_reg.params_["x"] > 0.0
    assert np.isfinite(m_reg.summary["se"].to_numpy()).all()


def test_unsupported_cadence_renewal_phase_and_unseen_levels():
    """Annual accounts followed only 6 months have NO observed annual renewals:
    - Fitting succeeds cleanly with full rank (no empty-cell collinearity).
    - predict_hazard(..., billing_cycle='annual', is_renewal_period=1) raises.
    - predict_survival caps annual support_end before any unobserved renewal and warns if horizon
      exceeds it.
    - Unseen billing_cycle, unseen covariate level, and unobserved period raise clearly."""
    base = pd.Timestamp("2024-01-01")
    rows = [
        # Monthly accounts followed 12 months (both off-cycle and renewal churns observed)
        ("m1", base, base + pd.DateOffset(months=1), "churn", "monthly", "a"),
        (
            "m2",
            base,
            base + pd.DateOffset(months=2) + pd.to_timedelta(14, unit="D"),
            "churn",
            "monthly",
            "b",
        ),
        ("m3", base, base + pd.DateOffset(months=6), "churn", "monthly", "a"),
        ("m4", base, base + pd.DateOffset(months=12), "active", "monthly", "b"),
        ("m5", base, base + pd.DateOffset(months=12), "active", "monthly", "a"),
        # Annual accounts followed ONLY 6 months (off-cycle churn observed, ZERO renewals observed!)
        (
            "a1",
            base,
            base + pd.DateOffset(months=2) + pd.to_timedelta(10, unit="D"),
            "churn",
            "annual",
            "a",
        ),
        ("a2", base, base + pd.DateOffset(months=6), "active", "annual", "b"),
        ("a3", base, base + pd.DateOffset(months=6), "active", "annual", "a"),
    ]
    design = StudyDesign.from_status(
        pd.DataFrame(rows, columns=["id", "origin", "exit", "status", "billing_cycle", "seg"]),
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=base + pd.DateOffset(months=12),
        billing_cycle_col="billing_cycle",
        covariate_cols=["seg"],
    )
    model = DiscreteHazard(baseline="constant", penalizer=0.01, renewal_tolerance=2.0).fit(design)
    assert model.converged_

    # Annual off-cycle hazard IS supported; annual renewal hazard is NOT supported -> raises
    h_off = model.predict_hazard({"seg": "a"}, billing_cycle="annual", is_renewal_period=0)
    assert (h_off["hazard"] > 0.0).all()
    with pytest.raises(TenureValidationError, match="no renewal opportunities"):
        model.predict_hazard({"seg": "a"}, billing_cycle="annual", is_renewal_period=1)

    # Unseen billing_cycle raises
    with pytest.raises(TenureValidationError, match="Unseen billing_cycle"):
        model.predict_survival({"seg": "a"}, billing_cycle="quarterly")

    # Unseen categorical covariate level raises
    with pytest.raises(TenureValidationError):
        model.predict_survival({"seg": "unseen_level"}, billing_cycle="monthly")

    # Annual survival curve stops at its 6-month support (never fabricates a month-12 drop)
    sf_ann = model.predict_survival({"seg": "a"}, billing_cycle="annual")
    ann_curve = sf_ann.curve(sf_ann.groups[0])
    six_mo_days = float((base + pd.DateOffset(months=6) - base).days)
    assert ann_curve.support_end <= six_mo_days + 1e-6

    # Shifted cycle_anchor placing an unobserved annual renewal at month 2 caps support_end < 60d
    with pytest.warns(UserWarning, match="no observed renewal opportunities"):
        sf_shifted = model.predict_survival(
            {"seg": "a"},
            billing_cycle="annual",
            origin="2024-01-01",
            cycle_anchor="2023-03-01",  # next annual renewal = 2024-03-01 (day 60)
            horizon=180.0,
        )
    shifted_curve = sf_shifted.curve(sf_shifted.groups[0])
    assert shifted_curve.support_end < 60.0

    # baseline='period' refuses unobserved periods
    m_per = DiscreteHazard(baseline="period", penalizer=0.01).fit(design)
    with pytest.raises(TenureValidationError, match="unobserved period"):
        m_per.predict_hazard({"seg": "a"}, billing_cycle="monthly", periods=[1, 99])


# --- 5. Synthetic mixed-cadence + off-cycle DGP recovery across seeds ----------------------------


@pytest.mark.parametrize("seed", [11, 29])
@pytest.mark.parametrize("delayed_entry", [False, True])
def test_mixed_cadence_dgp_recovers_renewal_and_off_cycle_hazards(seed: int, delayed_entry: bool):
    """T-20 acceptance oracle: recovers true monthly/quarterly/annual renewal hazards, off-cycle
    hazard, and covariate effect across seeds, both with and without delayed entry."""
    h_off_true = 0.012
    h_ren_true = {"monthly": 0.06, "quarterly": 0.14, "annual": 0.28}
    beta_promo_true = 0.50

    design = _simulate_mixed_cadence_dgp(
        seed=seed,
        n_per_cycle=700,
        h_off=h_off_true,
        h_ren=h_ren_true,
        beta_promo=beta_promo_true,
        delayed_entry=delayed_entry,
    )
    model = DiscreteHazard(
        link="cloglog",
        penalizer=0.0,
        base_period="month",
        baseline="constant",
        renewal_tolerance=2.0,
    ).fit(design)
    assert model.converged_

    # Covariate log-hazard ratio within 3.5 SE of truth
    row_promo = model.summary.loc[model.summary["covariate"] == "promo"].iloc[0]
    assert abs(row_promo["coef"] - beta_promo_true) < 3.5 * row_promo["se"]
    assert abs(row_promo["coef"] - beta_promo_true) < 0.15

    # Check recovered baseline (promo=0) off-cycle and renewal hazards for all 3 cadences
    for cyc, true_r in h_ren_true.items():
        h_df = model.predict_hazard({"promo": 0}, periods=[1], billing_cycle=cyc)
        h_off_hat = float(h_df.loc[h_df["is_renewal_period"] == 0, "hazard"].iloc[0])
        h_ren_hat = float(h_df.loc[h_df["is_renewal_period"] == 1, "hazard"].iloc[0])
        assert abs(h_off_hat - h_off_true) < 0.008, f"{cyc} off-cycle {h_off_hat} vs {h_off_true}"
        assert abs(h_ren_hat - true_r) < 0.055, f"{cyc} renewal {h_ren_hat} vs {true_r}"

    # Survival curves exhibit clear periodic renewal drops: annual stays flatter until month 12,
    # then drops sharply at month 12!
    sf = model.predict_survival(
        pd.DataFrame(
            {"promo": [0, 0, 0], "billing_cycle": ["monthly", "quarterly", "annual"]},
            index=["monthly", "quarterly", "annual"],
        )
    )
    # Just before month 12 (day 360) vs at month 12 (day 366, 2024 is leap year!)
    s_ann_pre = float(sf.survival_at([360.0], group="annual")["survival"].iloc[0])
    s_ann_post = float(sf.survival_at([366.0], group="annual")["survival"].iloc[0])
    # Jump across month 12 should reflect ~28% annual renewal churn (vs ~1.2% monthly off-cycle)
    rel_drop = 1.0 - s_ann_post / s_ann_pre
    assert 0.20 < rel_drop < 0.38


def test_shifted_mid_period_cycle_anchor_places_renewal_jump_at_exact_date():
    """A profile with a mid-month cycle_anchor gets an exact mid-period survival jump at the
    scheduled renewal date (Canonical Renewal-Timestamp Rule)."""
    design = _simulate_mixed_cadence_dgp(seed=7, n_per_cycle=400)
    model = DiscreteHazard(link="cloglog", baseline="constant", renewal_tolerance=2.0).fit(design)

    # Origin 2024-01-01, annual anchor 2023-03-15 -> next renewal = 2024-03-15 (day 74!)
    sf = model.predict_survival(
        {"promo": 0},
        billing_cycle="annual",
        origin="2024-01-01",
        cycle_anchor="2023-03-15",
    )
    curve = sf.curve(sf.groups[0])
    # Exact renewal jump point at day 74 (2024-03-15 - 2024-01-01 = 74 days in leap year 2024)
    assert np.any(np.isclose(curve.times, 74.0, atol=1e-6))
    s_before = float(sf.survival_at([73.0])["survival"].iloc[0])
    s_at = float(sf.survival_at([74.0])["survival"].iloc[0])
    assert (1.0 - s_at / s_before) > 0.18


def test_interval_cadence_switch_design_fits_and_integrates_with_outputs():
    """DiscreteHazard fits interval designs (cadence switches), handles duplicate
    billing_cycle_col in covariate_cols, and feeds summarize/profile_grid cleanly."""
    rows = [
        # Switcher monthly -> annual on Apr 1
        ("s1", "2024-01-01", "2024-01-01", "2024-04-01", 0, "monthly", "basic"),
        ("s1", "2024-01-01", "2024-04-01", "2025-04-01", 1, "annual", "basic"),
        ("s2", "2024-01-01", "2024-01-01", "2024-03-01", 0, "monthly", "pro"),
        ("s2", "2024-01-01", "2024-03-01", "2025-04-01", 0, "annual", "pro"),
        # Pure monthly
        ("m1", "2024-01-01", "2024-01-01", "2024-02-01", 1, "monthly", "basic"),
        ("m2", "2024-01-01", "2024-01-01", "2024-02-15", 1, "monthly", "pro"),
        ("m3", "2024-01-01", "2024-01-01", "2024-05-01", 1, "monthly", "basic"),
        ("m4", "2024-01-01", "2024-01-01", "2025-04-01", 0, "monthly", "pro"),
        # Pure annual
        ("a1", "2024-01-01", "2024-01-01", "2025-01-01", 1, "annual", "basic"),
        ("a2", "2024-01-01", "2024-01-01", "2024-07-15", 1, "annual", "pro"),
        ("a3", "2024-01-01", "2024-01-01", "2025-04-01", 0, "annual", "pro"),
    ]
    df = pd.DataFrame(
        rows,
        columns=["id", "origin", "start", "end", "event", "billing_cycle", "plan"],
    )
    design = StudyDesign.from_intervals(
        df,
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        billing_cycle_col="billing_cycle",
        covariate_cols=["plan", "billing_cycle"],  # intentionally includes billing_cycle_col
    )
    model = DiscreteHazard(baseline="log_period", penalizer=0.02, renewal_tolerance=2.0).fit(design)
    assert model.converged_

    grid = model.profile_grid("billing_cycle")
    assert list(grid.index) == ["annual", "monthly"]
    sf = model.predict_survival(grid)
    rep = summarize(
        sf, horizons=[90.0, 365.0], period_margin=25.0, ltv_horizon=365.0, min_at_risk=1
    )
    assert set(rep.table["group"]) == {"annual", "monthly"}
    assert (rep.table["ltv"] > 0.0).all()


def test_blocked_audit_prevents_fitting():
    """DiscreteHazard calls ensure_estimable and refuses designs blocked by audit."""
    base = pd.Timestamp("2024-01-01")
    # Unmapped status triggers TNR003 block
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "origin": [base, base, base],
            "exit": [
                base + pd.DateOffset(months=1),
                base + pd.DateOffset(months=2),
                base + pd.DateOffset(months=2),
            ],
            "status": ["churn", "active", "unknown_status"],
        }
    )
    design = StudyDesign.from_status(
        df,
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=base + pd.DateOffset(months=2),
    )
    with pytest.raises(TenureValidationError, match="status_map|TNR003"):
        DiscreteHazard().fit(design)
    assert tenure.DiscreteHazard is DiscreteHazard

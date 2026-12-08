"""Per-customer residual LTV (T-01): value of each CURRENT customer from today on.

Every numeric test checks against an oracle that does not share code with residual_ltv: closed
forms on a lifelines fit, hand-computed step-curve areas, the existing cohort-LTV function at
t0 = 0, or CoxPH.predict_survival + the exact GroupCurve.integral loop.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from lifelines import ExponentialFitter, WeibullFitter
from scipy.integrate import quad

import tenure
from tenure.estimators.survival import GroupCurve, SurvivalFunction
from tenure.exceptions import TenureValidationError

SNAPSHOT = pd.Timestamp("2026-05-31")
MONTH = 30.4375


def _exponential_design(n=3000, scale=200.0, seed=7, covariates=False):
    rng = np.random.default_rng(seed)
    age = rng.uniform(0, 1000, n)  # days since signup at the snapshot
    signup = SNAPSHOT - pd.to_timedelta(age, unit="D")
    churn_after = rng.exponential(scale, n)
    churned = churn_after < age
    churn = pd.Series(signup + pd.to_timedelta(churn_after, unit="D")).where(churned)
    df = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "signup_date": signup,
            "churn_date": churn,
            "plan": rng.choice(["basic", "premium"], n),
        }
    )
    return tenure.StudyDesign.from_event_dates(
        df,
        id_col="customer_id",
        origin_col="signup_date",
        churn_date_col="churn_date",
        active_as_of=SNAPSHOT,
        group_cols=["plan"],
        covariate_cols=["plan"] if covariates else None,
    )


def _period_sum(integral, t0, horizon, length, margin, discount, s_now):
    """Reference period loop, written independently of the implementation."""
    total = 0.0
    m = 0
    while m * length < horizon - 1e-12:
        a = t0 + m * length
        b = t0 + min((m + 1) * length, horizon)
        total += integral(a, b) * (1.0 + discount) ** (-m)
        m += 1
    return margin / length * total / s_now


# --- oracles -------------------------------------------------------------------------------------


def test_exponential_matches_closed_form_and_is_memoryless():
    design = _exponential_design()
    para = tenure.ParametricSurvival("exponential").fit(design)
    table = design.derive()
    ef = ExponentialFitter().fit(table["exit_tenure"], table["event"])
    theta = float(ef.lambda_)  # lifelines: S(t) = exp(-t / lambda_)

    margin, horizon, d = 12.0, 365.0, 0.01
    expected = _period_sum(
        lambda a, b: theta * (math.exp(-a / theta) - math.exp(-b / theta)),
        0.0,
        horizon,
        MONTH,
        margin,
        d,
        1.0,
    )
    result = tenure.residual_ltv(
        para, design, period_margin=margin, horizon=horizon, discount_rate=d
    )
    values = result.table["residual_ltv"].to_numpy()
    # Memoryless: every current customer, whatever their tenure, is worth the same from here.
    assert result.table["current_tenure"].std() > 100
    np.testing.assert_allclose(values, expected, rtol=1e-8)
    assert not result.table["truncated"].any()


def test_weibull_matches_lifelines_fit_integrated_by_quad():
    design = _exponential_design(seed=3)
    para = tenure.ParametricSurvival("weibull").fit(design)
    table = design.derive()
    wf = WeibullFitter().fit(table["exit_tenure"], table["event"])
    lam, rho = float(wf.lambda_), float(wf.rho_)

    def surv(t):
        return math.exp(-((t / lam) ** rho))

    result = tenure.residual_ltv(para, design, period_margin=10.0, horizon=200.0, period="week")
    sample = result.table.sample(25, random_state=0)
    for t0, got in zip(sample["current_tenure"], sample["residual_ltv"], strict=True):
        want = _period_sum(
            lambda a, b: quad(surv, a, b, epsabs=1e-12, epsrel=1e-12)[0],
            t0,
            200.0,
            7.0,
            10.0,
            0.0,
            surv(t0),
        )
        assert got == pytest.approx(want, rel=1e-7)


def _hand_curve() -> SurvivalFunction:
    curve = GroupCurve(
        times=np.array([0.0, 10.0, 20.0, 30.0]),
        survival=np.array([1.0, 0.8, 0.5, 0.4]),
        ci_lower=np.array([1.0, 0.8, 0.5, 0.4]),
        ci_upper=np.array([1.0, 0.8, 0.5, 0.4]),
        median=25.0,
        risk_times=np.array([0.0, 10.0, 20.0, 30.0]),
        n_at_risk=np.array([100.0, 80.0, 50.0, 40.0]),
        last_event_time=30.0,
    )
    return SurvivalFunction({"overall": curve}, time_unit="day")


def _status_design(active_tenures):
    """Actives at the given tenures, plus one churner and one early non-churn exit."""
    rows = [
        {
            "id": f"a{i}",
            "signup": SNAPSHOT - pd.to_timedelta(t, unit="D"),
            "exit": SNAPSHOT,
            "status": "active",
        }
        for i, t in enumerate(active_tenures)
    ]
    rows.append(
        {
            "id": "churner",
            "signup": SNAPSHOT - pd.to_timedelta(40, unit="D"),
            "exit": SNAPSHOT - pd.to_timedelta(20, unit="D"),
            "status": "cancelled",
        }
    )
    rows.append(
        {
            "id": "migrated",
            "signup": SNAPSHOT - pd.to_timedelta(40, unit="D"),
            "exit": SNAPSHOT - pd.to_timedelta(5, unit="D"),
            "status": "migrated",
        }
    )
    return tenure.StudyDesign.from_status(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="signup",
        exit_col="exit",
        status_col="status",
        status_map={"active": "censored", "cancelled": "event", "migrated": "censored"},
        active_as_of=SNAPSHOT,
    )


def test_hand_computed_step_curve_truncation_and_unsupported():
    design = _status_design([5, 15, 25, 35])
    # period=week (L=7), margin 7 -> margin/L = 1; horizon 14 -> two weekly periods; d = 10%.
    with pytest.warns(UserWarning, match="TNR005"):
        result = tenure.residual_ltv(
            _hand_curve(),
            design,
            period_margin=7.0,
            horizon=14.0,
            period="week",
            discount_rate=0.1,
        )
    t = result.table.set_index("id")
    # Only the four actives are current: the churner and the early (migrated) exit are not.
    assert list(t.index) == ["a0", "a1", "a2", "a3"]
    assert result.metadata["n_not_current"] == 2
    # t0=5, S=1: [5,12] = 5*1 + 2*.8 = 6.6 ; [12,19] = 7*.8 = 5.6, discounted once.
    assert t.loc["a0", "residual_ltv"] == pytest.approx(6.6 + 5.6 / 1.1)
    # t0=15, S=.8: [15,22] = 5*.8 + 2*.5 = 5.0 ; [22,29] = 7*.5 = 3.5.
    assert t.loc["a1", "residual_ltv"] == pytest.approx((5.0 + 3.5 / 1.1) / 0.8)
    assert not t.loc["a1", "truncated"]
    # t0=25, S=.5: support ends at 30 -> window cut to 5 days: 5*.5 / .5 = 5.
    assert t.loc["a2", "residual_ltv"] == pytest.approx(5.0)
    assert t.loc["a2", "effective_horizon"] == pytest.approx(5.0)
    assert t.loc["a2", "truncated"]
    # t0=35: already past support -> no number, never a fabricated 0.
    assert math.isnan(t.loc["a3", "residual_ltv"])
    assert t.loc["a3", "effective_horizon"] == 0.0 and t.loc["a3", "truncated"]
    assert result.metadata["n_truncated"] == 2
    assert result.metadata["n_unsupported"] == 1
    assert result.metadata["total_residual_ltv"] == pytest.approx(
        np.nansum(t["residual_ltv"].to_numpy())
    )


def test_new_customer_equals_cohort_ltv():
    design = _status_design([0, 3])
    sf = _hand_curve()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # fully supported: no TNR005 warning
        result = tenure.residual_ltv(
            sf, design, period_margin=9.0, horizon=26.0, period="week", discount_rate=0.05
        )
    cohort = tenure.survival_weighted_ltv(
        sf, period_margin=9.0, horizon=26.0, period="week", discount_rate=0.05
    )
    value_at_zero = result.table.set_index("id").loc["a0", "residual_ltv"]
    assert value_at_zero == pytest.approx(cohort["ltv"].iloc[0], rel=1e-12)


@pytest.mark.parametrize("strata", [None, ["plan"]])
def test_cox_matches_predict_survival_curve(strata):
    df = tenure.load_svod_demo(with_left_truncation=False)
    design = tenure.StudyDesign.from_event_dates(
        df,
        id_col="customer_id",
        origin_col="signup_date",
        churn_date_col="churn_date",
        active_as_of="2026-05-31",
        covariate_cols=["plan", "channel"],
    )
    cox = tenure.CoxPH(strata=strata).fit(design)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # oldest customers truncate; tested elsewhere
        result = tenure.residual_ltv(cox, period_margin=12.0, horizon=180.0, discount_rate=0.02)
    table = design.derive().set_index("id")
    scored = result.table[~result.table["truncated"]].sample(15, random_state=1)
    for cid, t0, got in zip(
        scored["id"], scored["current_tenure"], scored["residual_ltv"], strict=True
    ):
        profile = table.loc[[cid], ["plan", "channel"]]
        curve = cox.predict_survival(profile).curve(cox.predict_survival(profile).groups[0])
        s_now = float(curve.at(np.array([t0]))[0][0])
        want = _period_sum(curve.integral, t0, 180.0, MONTH, 12.0, 0.02, s_now)
        assert got == pytest.approx(want, rel=1e-10)
    assert result.table["group"].isna().all()


# --- support / model families --------------------------------------------------------------------


def test_hybrid_values_old_customers_km_cannot():
    design = _exponential_design(seed=11)
    km = tenure.KaplanMeier().fit(design, by="plan")
    para = tenure.ParametricSurvival("weibull").fit(design, by="plan")
    hyb = tenure.hybrid_survival(km, para)

    with pytest.warns(UserWarning, match="TNR005"):
        km_val = tenure.residual_ltv(km, design, period_margin=12.0, horizon=365.0, by="plan")
    assert km_val.metadata["n_truncated"] > 0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hyb_val = tenure.residual_ltv(hyb, design, period_margin=12.0, horizon=365.0, by="plan")
    assert not hyb_val.table["truncated"].any()
    assert hyb_val.table["residual_ltv"].notna().all()

    # Where the whole window sits inside the data, the hybrid IS the KM curve.
    km_short = tenure.residual_ltv(km, design, period_margin=12.0, horizon=30.0, by="plan")
    hyb_short = tenure.residual_ltv(hyb, design, period_margin=12.0, horizon=30.0, by="plan")
    inside = km_short.table["current_tenure"] < 100
    np.testing.assert_allclose(
        hyb_short.table.loc[inside, "residual_ltv"],
        km_short.table.loc[inside, "residual_ltv"],
        rtol=1e-12,
    )


def test_grouped_customers_use_their_own_group_curve():
    design = _exponential_design(seed=5)
    para = tenure.ParametricSurvival("weibull").fit(design, by="plan")
    result = tenure.residual_ltv(para, design, period_margin=12.0, horizon=90.0, by="plan")
    current = design.derive()
    current = current[current["event"] == 0].set_index("id")
    assert (result.table.set_index("id")["group"] == current["plan"]).all()
    # Per-group values equal a single-group call restricted to that group's curve.
    basic = para.survival_.curve("basic")
    sf_basic = SurvivalFunction({"basic": basic}, time_unit="day")
    only_basic = tenure.residual_ltv(sf_basic, design, period_margin=12.0, horizon=90.0)
    mask = result.table["group"] == "basic"
    np.testing.assert_allclose(
        result.table.loc[mask, "residual_ltv"],
        only_basic.table.loc[mask.to_numpy(), "residual_ltv"],
        rtol=1e-12,
    )


def test_interval_design_values_terminal_active_rows():
    panel = pd.DataFrame(
        {
            "id": ["a", "a", "b", "b", "c"],
            "signup": pd.to_datetime(["2025-01-01"] * 4 + ["2025-03-01"]),
            "start": pd.to_datetime(
                ["2025-01-01", "2025-02-01", "2025-01-01", "2025-02-01", "2025-03-01"]
            ),
            "stop": pd.to_datetime(
                ["2025-02-01", "2025-03-11", "2025-02-01", "2025-02-20", "2025-03-21"]
            ),
            "churned": [0, 0, 0, 1, 0],
        }
    )
    design = tenure.StudyDesign.from_intervals(
        panel,
        id_col="id",
        origin_col="signup",
        interval_start_col="start",
        interval_end_col="stop",
        event_col="churned",
    )
    result = tenure.residual_ltv(
        _hand_curve(), design, period_margin=7.0, horizon=7.0, period="week"
    )
    t = result.table.set_index("id")
    assert sorted(t.index) == ["a", "c"]  # b churned on its terminal interval
    assert t.loc["a", "current_tenure"] == pytest.approx(69.0)
    assert t.loc["c", "current_tenure"] == pytest.approx(20.0)
    assert result.metadata["as_of"] is None


# --- contract / errors ---------------------------------------------------------------------------


def test_report_contract_and_csv():
    design = _status_design([5, 15])
    report = tenure.audit(design, strictness="warn")
    result = tenure.residual_ltv(
        _hand_curve(), design, period_margin=7.0, horizon=7.0, period="week", audit_report=report
    )
    assert list(result.table.columns) == [
        "id",
        "group",
        "current_tenure",
        "requested_horizon",
        "effective_horizon",
        "residual_ltv",
        "period",
        "truncated",
    ]
    for key in (
        "horizon",
        "time_unit",
        "period",
        "period_margin",
        "discount_rate",
        "model",
        "as_of",
        "n_customers",
        "n_not_current",
        "n_truncated",
        "n_unsupported",
        "total_residual_ltv",
        "min_at_risk",
        "audit_verdict",
    ):
        assert key in result.metadata
    assert result.metadata["as_of"] == "2026-05-31"
    assert result.metadata["n_customers"] == 2
    csv = result.to_csv()
    assert csv.startswith("# horizon: 7.0") and "residual_ltv" in csv
    assert "ResidualLTV(n=2" in repr(result)


def test_errors():
    design = _exponential_design(seed=2, covariates=True)
    km = tenure.KaplanMeier().fit(design, by="plan")
    with pytest.raises(TenureValidationError, match="needs the design"):
        tenure.residual_ltv(km, period_margin=1.0, horizon=30.0)
    with pytest.raises(TenureValidationError, match="pass by="):
        tenure.residual_ltv(km, design, period_margin=1.0, horizon=30.0)
    with pytest.raises(TenureValidationError, match="no fitted curve"):
        sf = SurvivalFunction({"basic": km.survival_.curve("basic")}, time_unit="day")
        tenure.residual_ltv(sf, design, period_margin=1.0, horizon=30.0, by="plan")
    with pytest.raises(TenureValidationError, match="time_unit mismatch"):
        sf = SurvivalFunction({"overall": km.survival_.curve("basic")}, time_unit="week")
        tenure.residual_ltv(sf, design, period_margin=1.0, horizon=30.0)
    for bad in (0.0, -5.0, float("inf"), float("nan")):
        with pytest.raises(TenureValidationError, match="horizon"):
            tenure.residual_ltv(km, design, period_margin=1.0, horizon=bad, by="plan")
    with pytest.raises(TenureValidationError, match="discount_rate"):
        tenure.residual_ltv(
            km, design, period_margin=1.0, horizon=30.0, by="plan", discount_rate=-1.0
        )

    with pytest.raises(TenureValidationError, match="TimeVaryingCox"):
        tenure.residual_ltv(tenure.TimeVaryingCox(), design, period_margin=1.0, horizon=30.0)


def test_no_current_customers_raises():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "signup": pd.to_datetime(["2025-01-01", "2025-02-01"]),
            "churn": pd.to_datetime(["2025-03-01", "2025-04-01"]),
        }
    )
    design = tenure.StudyDesign.from_event_dates(
        df, id_col="id", origin_col="signup", churn_date_col="churn", active_as_of="2025-06-01"
    )
    with pytest.raises(TenureValidationError, match="No current customers"):
        tenure.residual_ltv(_hand_curve(), design, period_margin=1.0, horizon=7.0)


def test_cv_fold_designs_keep_the_snapshot():
    design = _exponential_design(n=200, seed=4)
    train, _ = tenure.panel_folds(design, k=2)[0]
    assert train.active_as_of == design.active_as_of == SNAPSHOT

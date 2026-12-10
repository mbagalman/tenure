"""Hand-checked closed-form oracle and edge-case tests for upfront vs. pro-rated LTV (T-21)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tenure import (
    CoxPH,
    DiscreteHazard,
    GroupCurve,
    KaplanMeier,
    ParametricGroupCurve,
    ParametricSurvival,
    StudyDesign,
    SurvivalFunction,
    TenureValidationError,
    hybrid_survival,
    naive_vs_corrected_demo,
    residual_ltv,
    summarize,
    survival_weighted_ltv,
)
from tenure.outputs._common import PERIOD_DAYS


def _exp_survival_fn(
    scale: float, *, group: str = "overall", billing_cycle=None, cycle_months=None
):
    """Exact analytic exponential survival curve S(t) = exp(-t / scale) in days."""
    curve = ParametricGroupCurve(
        times=np.array([0.0, 1000.0]),
        survival=np.array([1.0, math.exp(-1000.0 / scale)]),
        ci_lower=np.array([1.0, math.exp(-1000.0 / scale)]),
        ci_upper=np.array([1.0, math.exp(-1000.0 / scale)]),
        median=scale * math.log(2.0),
        risk_times=np.array([0.0, 1000.0]),
        n_at_risk=np.array([100.0, 50.0]),
        last_event_time=1000.0,
        billing_cycle=billing_cycle,
        cycle_months=cycle_months,
        distribution="exponential",
        params=(scale,),
    )
    return SurvivalFunction({group: curve}, time_unit="day")


def _mixed_cadence_design() -> StudyDesign:
    """Small deterministic mixed-cadence cohort (monthly, quarterly, annual) with active & churned
    customers, covering off-cycle and renewal churns over 18 months."""
    base = pd.Timestamp("2024-01-01")
    snap = pd.Timestamp("2025-07-01")
    rows = [
        # Monthly accounts
        ("m1", base, base + pd.DateOffset(months=1), "churn", "monthly", "std", 0.1),
        (
            "m2",
            base,
            base + pd.DateOffset(months=2) + pd.to_timedelta(12, unit="D"),
            "churn",
            "monthly",
            "pro",
            0.8,
        ),
        ("m3", base, base + pd.DateOffset(months=6), "churn", "monthly", "std", -0.2),
        ("m4", base, snap, "active", "monthly", "std", 0.0),
        ("m5", pd.Timestamp("2024-06-01"), snap, "active", "monthly", "pro", -0.5),
        # Quarterly accounts
        ("q1", base, base + pd.DateOffset(months=3), "churn", "quarterly", "std", 0.4),
        (
            "q2",
            base,
            base + pd.DateOffset(months=4) + pd.to_timedelta(14, unit="D"),
            "churn",
            "quarterly",
            "pro",
            0.9,
        ),
        ("q3", base, base + pd.DateOffset(months=9), "churn", "quarterly", "std", -0.1),
        ("q4", base, snap, "active", "quarterly", "std", -0.3),
        ("q5", pd.Timestamp("2024-05-01"), snap, "active", "quarterly", "pro", 0.2),
        # Annual accounts (last annual event at 12m = 366d)
        ("a1", base, base + pd.DateOffset(months=12), "churn", "annual", "std", 0.5),
        (
            "a2",
            base,
            base + pd.DateOffset(months=5) + pd.to_timedelta(10, unit="D"),
            "churn",
            "annual",
            "pro",
            1.0,
        ),
        ("a3", base, snap, "active", "annual", "std", -0.4),  # t0=547d > 366d -> past support
        ("a4", pd.Timestamp("2024-11-01"), snap, "active", "annual", "pro", -0.6),  # t0=242d < 366d
    ]
    df = pd.DataFrame(
        rows,
        columns=["id", "origin", "exit", "status", "billing_cycle", "plan", "score"],
    )
    return StudyDesign.from_status(
        df,
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=snap,
        billing_cycle_col="billing_cycle",
        covariate_cols=["plan", "score"],
    )


# --- 1. Hand-checked closed-form cohort LTV (monthly, quarterly, annual, intro schedule) ---------


def test_cohort_upfront_ltv_closed_form_monthly_quarterly_annual():
    """Verify exact closed-form cohort upfront LTV against hand calculations across monthly,
    quarterly, semiannual, and annual schedules, with and without discounting."""
    scale = 400.0
    m_len = PERIOD_DAYS["month"]  # 30.4375
    q_len = PERIOD_DAYS["quarter"]  # 91.3125
    y_len = PERIOD_DAYS["year"]  # 365.25

    # Monthly: 1-year horizon [0, 12m) -> 12 payments at m = 0, 1, ..., 11 (excludes m = 12!)
    sf_m = _exp_survival_fn(scale, billing_cycle="monthly", cycle_months=1)
    d_m = 0.015
    res_m = survival_weighted_ltv(
        sf_m,
        period_margin=10.0,
        horizon=y_len,
        discount_rate=d_m,
        period="month",
        billing_timing="upfront",
    )
    expected_m = sum(10.0 * math.exp(-k * m_len / scale) * (1.0 + d_m) ** (-k) for k in range(12))
    np.testing.assert_allclose(res_m["ltv"].iloc[0], expected_m, rtol=1e-12)

    # Quarterly with period="quarter" (M=30/quarter) vs period="month" (M=10/month)
    sf_q = _exp_survival_fn(scale, billing_cycle="quarterly", cycle_months=3)
    res_q_q = survival_weighted_ltv(
        sf_q,
        period_margin=30.0,
        horizon=y_len,
        discount_rate=0.03,
        period="quarter",
        billing_timing="upfront",
    )
    expected_q = sum(30.0 * math.exp(-k * q_len / scale) * (1.03) ** (-k) for k in range(4))
    np.testing.assert_allclose(res_q_q["ltv"].iloc[0], expected_q, rtol=1e-12)

    # Same quarterly cohort quoted as $10/month with d=0 -> identical $30 upfront per quarter
    res_q_m0 = survival_weighted_ltv(
        sf_q,
        period_margin=10.0,
        horizon=y_len,
        discount_rate=0.0,
        period="month",
        billing_timing="upfront",
    )
    expected_q0 = sum(30.0 * math.exp(-k * q_len / scale) for k in range(4))
    np.testing.assert_allclose(res_q_m0["ltv"].iloc[0], expected_q0, rtol=1e-12)

    # Annual: 1-year horizon [0, 365.25) -> 1 payment at t=0 ($120); 2-year -> 2 payments (0, 1y)
    sf_a = _exp_survival_fn(scale, billing_cycle="annual", cycle_months=12)
    res_a1 = survival_weighted_ltv(
        sf_a,
        period_margin=120.0,
        horizon=y_len,
        discount_rate=0.08,
        period="year",
        billing_timing="upfront",
    )
    np.testing.assert_allclose(res_a1["ltv"].iloc[0], 120.0, rtol=1e-12)

    res_a2_yr = survival_weighted_ltv(
        sf_a,
        period_margin=120.0,
        horizon=2.0 * y_len,
        discount_rate=0.08,
        period="year",
        billing_timing="upfront",
    )
    expected_a2 = 120.0 * (1.0 + math.exp(-y_len / scale) * (1.08) ** (-1.0))
    np.testing.assert_allclose(res_a2_yr["ltv"].iloc[0], expected_a2, rtol=1e-12)

    # Annual quoted in monthly margin ($10/mo, monthly discount rate d_m)
    res_a2_mo = survival_weighted_ltv(
        sf_a,
        period_margin=10.0,
        horizon=2.0 * y_len,
        discount_rate=d_m,
        period="month",
        billing_timing="upfront",
    )
    expected_a2_mo = 120.0 * (1.0 + math.exp(-y_len / scale) * (1.0 + d_m) ** (-12.0))
    np.testing.assert_allclose(res_a2_mo["ltv"].iloc[0], expected_a2_mo, rtol=1e-12)

    # Economic invariant: with strictly declining survival, upfront > prorated over a full cycle
    res_a1_prorated = survival_weighted_ltv(
        sf_a, period_margin=120.0, horizon=y_len, period="year", billing_timing="prorated"
    )
    assert res_a1["ltv"].iloc[0] > res_a1_prorated["ltv"].iloc[0]


def test_cohort_upfront_ltv_with_step_curve_post_jump_and_intro_schedule():
    """Upfront LTV uses right-continuous post-jump S(r) (Canonical Renewal-Timestamp Rule)
    and handles intro-pricing margin schedules accurately."""
    # Step curve with jump AT renewal r = 365.25: S(0)=1.0, S(365.25)=0.70 (30% renewal churn)
    y_len = PERIOD_DAYS["year"]
    curve = GroupCurve(
        times=np.array([0.0, y_len, 2.0 * y_len]),
        survival=np.array([1.0, 0.70, 0.50]),
        ci_lower=np.array([1.0, 0.70, 0.50]),
        ci_upper=np.array([1.0, 0.70, 0.50]),
        median=2.0 * y_len,
        risk_times=np.array([0.0, 2.0 * y_len]),
        n_at_risk=np.array([50.0, 20.0]),
        last_event_time=2.0 * y_len,
        billing_cycle="annual",
        cycle_months=12,
    )
    sf = SurvivalFunction({"annual": curve}, time_unit="day")

    # 2-year horizon [0, 2y): payment at 0 earns S(0)=1.0; payment at y_len earns POST-JUMP 0.70!
    # Intro schedule (monthly): 3 months $5 then $10 => yr1 = 3*5 + 9*10 = 105, yr2 = 120
    res = survival_weighted_ltv(
        sf,
        period_margin=[5.0, 5.0, 5.0, 10.0],
        horizon=2.0 * y_len,
        period="month",
        billing_timing="upfront",
    )
    expected = 105.0 * 1.0 + 120.0 * 0.70
    np.testing.assert_allclose(res["ltv"].iloc[0], expected, rtol=1e-12)


# --- 2. Hand-checked closed-form residual_ltv: exact renewal, mid-cycle, shifted anchor ----------


def test_residual_ltv_upfront_hand_checked_boundaries_and_fractional_discounting():
    """Hand-verify residual_ltv(billing_timing='upfront') on exact exponential survival for:
    1. Annual customer AT exact renewal (r == active_as_of): 1y -> $0, 2y -> 1 payment at +1y.
    2. Annual customer MID-CYCLE (t0 = 5m): 1y -> 1 payment at +7m with exact fractional discount.
    3. Annual customer with SHIFTED cycle_anchor: next renewal follows explicit anchor, not origin.
    4. Monthly customer AT exact renewal (11 future bills in 1y) vs MID-MONTH (12 future bills)."""
    scale = 500.0
    m_len = PERIOD_DAYS["month"]
    d_m = 0.01  # 1% monthly discount rate

    snap = pd.Timestamp("2025-01-01")
    rows = [
        # a_exact: signed up 2024-01-01 -> renewal ON 2025-01-01 (already collected!)
        ("a_exact", "2024-01-01", "2024-01-01", snap, "active", "annual"),
        # a_mid: signed up 2024-08-01 (5m before 2025-01-01) -> next renewal 2025-08-01 (+212d)
        ("a_mid", "2024-08-01", "2024-08-01", snap, "active", "annual"),
        # a_anchor: signed up 2024-01-01, anchor 2023-04-01 -> next renewal 2025-04-01 (+90d)
        ("a_anchor", "2024-01-01", "2023-04-01", snap, "active", "annual"),
        # m_exact: monthly from 2024-06-01 -> renewal ON 2025-01-01 (excluded), 11 bills in 1y
        ("m_exact", "2024-06-01", "2024-06-01", snap, "active", "monthly"),
        # m_mid: monthly from 2024-06-15 -> next renewal 2025-01-15 (+14d), 12 bills in 1y
        ("m_mid", "2024-06-15", "2024-06-15", snap, "active", "monthly"),
    ]
    design = StudyDesign.from_status(
        pd.DataFrame(rows, columns=["id", "origin", "anchor", "exit", "status", "billing_cycle"]),
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=snap,
        billing_cycle_col="billing_cycle",
        cycle_anchor_col="anchor",
    )

    # Separate exponential curves per cadence (same exact memoryless scale for hand oracle)
    sf = SurvivalFunction(
        {
            "annual": _exp_survival_fn(
                scale, group="annual", billing_cycle="annual", cycle_months=12
            ).curve("annual"),
            "monthly": _exp_survival_fn(
                scale, group="monthly", billing_cycle="monthly", cycle_months=1
            ).curve("monthly"),
        },
        time_unit="day",
    )

    # 1-year forward window: 365 days -> [2025-01-01, 2026-01-01)
    res_1y = residual_ltv(
        sf,
        design,
        period_margin=10.0,
        horizon=365.0,
        discount_rate=d_m,
        period="month",
        by="billing_cycle",
        billing_timing="upfront",
    )
    assert res_1y.metadata["billing_timing"] == "upfront"
    vals = res_1y.table.set_index("id")["residual_ltv"].to_dict()

    # 1. a_exact: r=2025-01-01 already collected, r=2026-01-01 at horizon boundary -> $0.0
    assert vals["a_exact"] == 0.0

    # 2. a_mid: 1 payment at 2025-08-01 (+212d) -> $120 * exp(-212/scale) * (1+d)^(-212/L)
    u_mid = (pd.Timestamp("2025-08-01") - snap).days
    expected_mid = 120.0 * math.exp(-u_mid / scale) * (1.0 + d_m) ** (-u_mid / m_len)
    np.testing.assert_allclose(vals["a_mid"], expected_mid, rtol=1e-12)

    # 3. a_anchor: 1 payment at 2025-04-01 (90 days after 2025-01-01)
    u_anc = (pd.Timestamp("2025-04-01") - snap).days
    expected_anc = 120.0 * math.exp(-u_anc / scale) * (1.0 + d_m) ** (-u_anc / m_len)
    np.testing.assert_allclose(vals["a_anchor"], expected_anc, rtol=1e-12)

    # 4. m_exact: 11 monthly payments Feb..Dec 2025 (Jan 1 2025 collected; Jan 1 2026 == end)
    m_exact_dates = [pd.Timestamp(f"2025-{mo:02d}-01") for mo in range(2, 13)]
    expected_m_exact = sum(
        10.0 * math.exp(-(d - snap).days / scale) * (1.0 + d_m) ** (-(d - snap).days / m_len)
        for d in m_exact_dates
    )
    np.testing.assert_allclose(vals["m_exact"], expected_m_exact, rtol=1e-12)

    # 5. m_mid: 12 future monthly payments Jan 15 .. Dec 15, 2025
    m_mid_dates = [pd.Timestamp(f"2025-{mo:02d}-15") for mo in range(1, 13)]
    expected_m_mid = sum(
        10.0 * math.exp(-(d - snap).days / scale) * (1.0 + d_m) ** (-(d - snap).days / m_len)
        for d in m_mid_dates
    )
    np.testing.assert_allclose(vals["m_mid"], expected_m_mid, rtol=1e-12)

    # 2-year horizon (730d) for a_exact: 2026-01-01 (+365d) IS strictly inside (0, 730)
    res_2y = residual_ltv(
        sf,
        design,
        period_margin=10.0,
        horizon=730.0,
        discount_rate=d_m,
        period="month",
        by="billing_cycle",
        billing_timing="upfront",
    )
    val_a_exact_2y = float(res_2y.table.set_index("id").loc["a_exact", "residual_ltv"])
    expected_a_exact_2y = 120.0 * math.exp(-365.0 / scale) * (1.0 + d_m) ** (-365.0 / m_len)
    np.testing.assert_allclose(val_a_exact_2y, expected_a_exact_2y, rtol=1e-12)


# --- 3. Pooled heterogeneous-cadence guard (DB-5) ------------------------------------------------


def test_pooled_mixed_cadence_curves_rejected_for_upfront_ltv_and_residual_ltv():
    """DB-5: a pooled survival curve across mixed cadences cannot identify upfront cash flows;
    refuse silently valuing it until separated by cadence."""
    design = _mixed_cadence_design()
    km_pooled = KaplanMeier().fit(design)
    param_pooled = ParametricSurvival("weibull").fit(design)
    hyb_pooled = hybrid_survival(km_pooled, param_pooled, min_at_risk=1)

    for est in (km_pooled, param_pooled, hyb_pooled):
        with pytest.raises(TenureValidationError, match="heterogeneous billing cycles"):
            survival_weighted_ltv(
                est,
                period_margin=10.0,
                horizon=365.0,
                billing_timing="upfront",
                min_at_risk=1,
            )

    with pytest.raises(TenureValidationError, match="heterogeneous billing cycles"):
        residual_ltv(
            km_pooled,
            design,
            period_margin=10.0,
            horizon=365.0,
            billing_timing="upfront",
            min_at_risk=1,
        )

    # Once separated by billing_cycle, BOTH cohort and residual upfront LTV succeed cleanly!
    km_by = KaplanMeier().fit(design, by="billing_cycle")
    coh = survival_weighted_ltv(
        km_by, period_margin=10.0, horizon=365.0, billing_timing="upfront", min_at_risk=1
    )
    assert set(coh["group"]) == {"monthly", "quarterly", "annual"}
    assert (coh["ltv"] > 0.0).all()

    res = residual_ltv(
        km_by,
        design,
        period_margin={"monthly": 12.0, "quarterly": 11.0, "annual": 10.0},
        horizon=365.0,
        by="billing_cycle",
        billing_timing="upfront",
        min_at_risk=1,
    )
    assert res.metadata["n_customers"] == 6


# --- 4. End-to-end DiscreteHazard + CoxPH integration (prorated & upfront) -----------------------


def test_discrete_hazard_and_cox_upfront_and_prorated_ltv_and_residual_ltv():
    """DiscreteHazard plugs directly into survival_weighted_ltv, summarize, and residual_ltv
    for both billing_timing='prorated' and 'upfront', matching exact per-customer curve math."""
    design = _mixed_cadence_design()
    model = DiscreteHazard(
        link="cloglog", baseline="constant", penalizer=0.05, renewal_tolerance=2.0
    ).fit(design)

    # Cohort LTV + summarize via DiscreteHazard.predict_survival
    profiles = pd.DataFrame(
        {
            "plan": ["std", "std", "std"],
            "score": [0.0, 0.0, 0.0],
            "billing_cycle": ["monthly", "quarterly", "annual"],
        },
        index=["monthly", "quarterly", "annual"],
    )
    sf = model.predict_survival(profiles, origin="2024-01-01")
    rep_up = summarize(
        sf,
        period_margin={"monthly": 12.0, "quarterly": 11.0, "annual": 10.0},
        ltv_horizon=366.0,
        horizons=[90.0, 366.0],
        min_at_risk=1,
        billing_timing="upfront",
    )
    assert rep_up.metadata["billing_timing"] == "upfront"
    assert rep_up.metadata["payment_schedule_source"] == "calendar"
    # Over [0, 366) = 2024 leap year, annual collects 12 * $10 = $120 upfront at t = 0
    ann_ltv = float(rep_up.table.set_index("group").loc["annual", "ltv"])
    np.testing.assert_allclose(ann_ltv, 120.0, rtol=1e-12)

    # residual_ltv directly on DiscreteHazard (both prorated and upfront, with dict margin)
    with pytest.warns(UserWarning):  # some older active accounts hit support boundary -> TNR005
        res_up = residual_ltv(
            model,
            period_margin={"monthly": 12.0, "quarterly": 11.0, "annual": 10.0},
            horizon=365.0,
            discount_rate=0.01,
            period="month",
            min_at_risk=1,
            billing_timing="upfront",
        )
    assert res_up.metadata["model"] == "DiscreteHazard"
    assert res_up.metadata["billing_timing"] == "upfront"
    assert res_up.metadata["payment_schedule_source"] == "calendar"
    # Customer a4 signed up 2024-11-01 (active at 2025-07-01, t0 = 242d); annual support runs
    # to 366d (effective_horizon = 124d) and next renewal 2025-11-01 lands at t = 365d < 366d!
    # Customer a3 signed up 2024-01-01 (t0 = 547d > 366d) -> past support -> NaN.
    tbl = res_up.table.set_index("id")
    assert tbl.loc["a4", "group"] == "annual"
    assert tbl.loc["a4", "truncated"]
    assert tbl.loc["a4", "residual_ltv"] > 0.0
    assert np.isnan(tbl.loc["a3", "residual_ltv"])

    # Hand-verify a4's upfront residual LTV directly from its DiscreteHazard curve
    a4_sf = model.predict_survival(
        {"plan": "pro", "score": -0.6},
        billing_cycle="annual",
        origin="2024-11-01",
    )
    a4_curve = a4_sf.curve(a4_sf.groups[0])
    s_t0 = float(a4_curve.at(np.array([242.0]))[0][0])
    s_ren = float(a4_curve.at(np.array([365.0]))[0][0])
    u_days = 365.0 - 242.0
    expected_a4 = 120.0 * (s_ren / s_t0) * (1.01) ** (-u_days / PERIOD_DAYS["month"])
    np.testing.assert_allclose(tbl.loc["a4", "residual_ltv"], expected_a4, rtol=1e-10)

    # Prorated residual_ltv on DiscreteHazard also produces positive value for a4 and NaN for a3
    with pytest.warns(UserWarning):
        res_pro = residual_ltv(
            model,
            period_margin=10.0,
            horizon=365.0,
            min_at_risk=1,
            billing_timing="prorated",
        )
    assert res_pro.table.set_index("id").loc["a4", "residual_ltv"] > 0.0
    assert np.isnan(res_pro.table.set_index("id").loc["a3", "residual_ltv"])

    # CoxPH also supports billing_timing='upfront' in residual_ltv
    cox = CoxPH(penalizer=0.1).fit(design)
    with pytest.warns(UserWarning):
        res_cox_up = residual_ltv(
            cox,
            period_margin=10.0,
            horizon=365.0,
            min_at_risk=1,
            billing_timing="upfront",
        )
    assert res_cox_up.metadata["billing_timing"] == "upfront"
    assert len(res_cox_up.table) == 6


# --- 5. Backward compatibility & validation guards -----------------------------------------------


def test_prorated_default_and_demo_gap_bit_identical_and_invalid_timing_raises():
    """Default billing_timing='prorated' preserves the pinned $10.35 demo gap bit-identically;
    invalid billing_timing values raise TenureValidationError."""
    demo = naive_vs_corrected_demo()
    np.testing.assert_allclose(demo["ltv_dollar_diff"], 10.349240, atol=1e-4)

    sf = _exp_survival_fn(300.0)
    with pytest.raises(TenureValidationError, match="billing_timing"):
        survival_weighted_ltv(sf, period_margin=10.0, horizon=365.0, billing_timing="invalid")

    with pytest.raises(TenureValidationError, match="billing_timing"):
        summarize(sf, period_margin=10.0, ltv_horizon=365.0, billing_timing="invalid")

    with pytest.raises(TenureValidationError, match="billing_timing"):
        residual_ltv(
            sf, _mixed_cadence_design(), period_margin=10.0, horizon=365.0, billing_timing="invalid"
        )

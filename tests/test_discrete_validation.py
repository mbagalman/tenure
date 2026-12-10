"""Cutoff, scoring, and out-of-time validation tests for DiscreteHazard (T-23)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tenure import (
    CoxPH,
    DiscreteHazard,
    StudyDesign,
    TenureValidationError,
    brier,
    calibration,
    churn_risk_scores,
    concordance,
    cross_validate,
    integrated_brier,
    landmark,
    temporal_holdout,
)
from tenure.validation.split import TestCohort as _TestCohort


def _simulate_staggered_billing_dgp(
    *,
    seed: int = 42,
    n_per_cycle: int = 500,
    shift_anchors: bool = True,
) -> StudyDesign:
    """Staggered-signup mixed-cadence + off-cycle DGP over 24 months (2023-01-01 to 2025-01-01).

    Monthly (1m), quarterly (3m), and annual (12m) accounts with strong renewal spikes, mild
    off-cycle churn, binary covariate ``promo``, and optional shifted renewal anchors (modeling
    delayed/migrated/re-anchored subscriptions whose renewal phase differs from origin).
    """
    rng = np.random.default_rng(seed)
    h_off = 0.008
    h_ren = {"monthly": 0.055, "quarterly": 0.16, "annual": 0.35}
    cycle_months = {"monthly": 1, "quarterly": 3, "annual": 12}
    lam_off = -np.log(1.0 - h_off)
    lam_ren = {c: -np.log(1.0 - h) for c, h in h_ren.items()}

    start_cal = pd.Timestamp("2023-01-01")
    snapshot = pd.Timestamp("2025-01-01")
    rows = []
    cid = 0

    for cyc, c_m in cycle_months.items():
        for _ in range(n_per_cycle):
            cid += 1
            # Stagger origins across months 0..14 so cutoff at month 18 has ample supported
            # training tenure (up to 18m) AND active test customers at tenures 4..18m.
            orig_offset_m = int(rng.integers(0, 15))
            origin = start_cal + pd.DateOffset(months=orig_offset_m)
            if shift_anchors and c_m > 1:
                # Uniform renewal phase within the billing cycle (re-anchored / migrated accounts)
                phase_shift = int(rng.integers(0, c_m))
                anchor = origin - pd.DateOffset(months=phase_shift)
            else:
                anchor = origin

            promo = int(rng.random() < 0.5)
            mult = float(np.exp(0.55 * promo))
            churn_date = pd.NaT

            # Step month-by-month from origin until snapshot
            m = 1
            while True:
                b_lo = origin + pd.DateOffset(months=m - 1)
                b_hi = origin + pd.DateOffset(months=m)
                if b_lo >= snapshot:
                    break
                eff_hi = min(b_hi, snapshot)
                frac_m = (eff_hi - b_lo).days / max((b_hi - b_lo).days, 1)
                p_off = -np.expm1(-lam_off * mult * frac_m)
                if rng.random() < p_off:
                    days = max(round((eff_hi - b_lo).days * float(rng.uniform(0.25, 0.75))), 4)
                    cand = b_lo + pd.to_timedelta(days, unit="D")
                    if cand <= snapshot:
                        churn_date = cand
                    break

                # Check if b_hi is a scheduled renewal from anchor (and <= snapshot)
                months_from_anc = (b_hi.year - anchor.year) * 12 + (b_hi.month - anchor.month)
                if b_hi <= snapshot and months_from_anc > 0 and months_from_anc % c_m == 0:
                    p_ren = -np.expm1(-lam_ren[cyc] * mult)
                    if rng.random() < p_ren:
                        churn_date = b_hi
                        break
                m += 1

            rows.append(
                {
                    "id": cid,
                    "origin": origin,
                    "anchor": anchor,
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
        billing_cycle_col="billing_cycle",
        cycle_anchor_col="anchor",
        covariate_cols=["promo", "billing_cycle"],
    )


# --- 1. Prediction-time-only / zero post-cutoff leakage + opt-in future_schedule -----------------


def test_ordinary_forecasts_never_leak_post_cutoff_cadence_switches():
    """DB-6: realized post-cutoff switches in TestCohort.paths must NOT affect ordinary
    predictions; explicit future_schedule opt-in changes predictions cleanly."""
    rows = [
        # Monthly accounts (including a 2023-07-01 account so monthly has 12m training support)
        ("s_switch", "2024-01-01", "2024-01-01", "2024-08-01", 0, "monthly", "std"),
        ("s_switch", "2024-01-01", "2024-08-01", "2025-01-01", 1, "annual", "std"),
        ("s_stay", "2024-01-01", "2024-01-01", "2025-01-01", 0, "monthly", "std"),
        ("m0", "2023-07-01", "2023-07-01", "2024-07-01", 1, "monthly", "std"),
        ("m1", "2024-01-01", "2024-01-01", "2024-02-01", 1, "monthly", "std"),
        ("m2", "2024-01-01", "2024-01-01", "2024-03-15", 1, "monthly", "pro"),
        ("m3", "2024-01-01", "2024-01-01", "2024-05-01", 1, "monthly", "std"),
        ("m4", "2024-01-01", "2024-01-01", "2024-09-01", 1, "monthly", "pro"),
        ("m5", "2024-01-01", "2024-01-01", "2025-01-01", 0, "monthly", "pro"),
        # Annual accounts (pre- and post-cutoff)
        ("a1", "2023-07-01", "2023-07-01", "2024-07-01", 1, "annual", "std"),
        ("a2", "2023-07-01", "2023-07-01", "2024-03-15", 1, "annual", "pro"),
        ("a3", "2024-01-01", "2024-01-01", "2024-10-15", 1, "annual", "std"),
        ("a4", "2024-01-01", "2024-01-01", "2025-01-01", 0, "annual", "pro"),
    ]
    design = StudyDesign.from_intervals(
        pd.DataFrame(
            rows, columns=["id", "origin", "start", "end", "event", "billing_cycle", "plan"]
        ),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        billing_cycle_col="billing_cycle",
        covariate_cols=["plan"],
    )
    train, test = temporal_holdout(design, "2024-07-01")
    # s_switch must appear as monthly in test.table (as of cutoff 2024-07-01)
    sw_row = test.table.set_index("id").loc["s_switch"]
    assert sw_row["billing_cycle"] == "monthly"
    assert pd.Timestamp(sw_row["cycle_anchor"]) == pd.Timestamp("2024-01-01")

    model = DiscreteHazard(baseline="constant", penalizer=0.05, renewal_tolerance=2.0).fit(train)

    # Construct an identical TestCohort whose paths have NO post-cutoff switch for s_switch
    paths_no_sw = test.paths.copy()
    paths_no_sw.loc[paths_no_sw["id"] == "s_switch", "billing_cycle"] = "monthly"
    test_no_sw = _TestCohort(
        table=test.table.copy(),
        paths=paths_no_sw,
        prediction_time=test.prediction_time,
        time_unit=test.time_unit,
        covariate_cols=test.covariate_cols,
        billing_cycle_col=test.billing_cycle_col,
        cycle_anchor_col=test.cycle_anchor_col,
        cycle_months=test.cycle_months,
    )

    # Ordinary forecasts are bit-identical despite post-cutoff switch in test.paths!
    b_orig = brier(model, test, [60.0, 120.0])
    b_nosw = brier(model, test_no_sw, [60.0, 120.0])
    np.testing.assert_allclose(b_orig.table["brier"], b_nosw.table["brier"], atol=0.0)

    c_orig = concordance(model, test, horizon=120.0)
    c_nosw = concordance(model, test_no_sw, horizon=120.0)
    assert c_orig.estimate == c_nosw.estimate

    # Opt-in future_schedule DOES alter s_switch's survival curve cleanly (switching to annual on
    # 2024-08-01 removes monthly renewals Sep..Dec and shifts renewal out 12 months!).
    sf_const = model.predict_survival(
        {"plan": "std"},
        billing_cycle="monthly",
        origin="2024-01-01",
    )
    sf_sched = model.predict_survival(
        {"plan": "std"},
        billing_cycle="monthly",
        origin="2024-01-01",
        future_schedule=[("2024-08-01", "annual")],
    )
    # Before the switch (2024-07-01 = day 182), both curves are bit-identical
    s_pre_const = float(sf_const.survival_at([182.0])["survival"].iloc[0])
    s_pre_sched = float(sf_sched.survival_at([182.0])["survival"].iloc[0])
    np.testing.assert_allclose(s_pre_const, s_pre_sched, rtol=1e-12)
    # After the switch (day 305), the scheduled annual switcher skipped monthly renewals
    s_post_const = float(sf_const.survival_at([305.0])["survival"].iloc[0])
    s_post_sched = float(sf_sched.survival_at([305.0])["survival"].iloc[0])
    assert s_post_sched != s_post_const

    # Also verify landmark() preserves renewal anchor and fits DiscreteHazard cleanly
    lm = landmark(design, landmark_time=90.0)
    assert lm.billing_cycle_col == "billing_cycle"
    assert lm.cycle_anchor_col is not None
    m_lm = DiscreteHazard(baseline="constant", penalizer=0.05).fit(lm)
    assert m_lm.converged_

    # Parity: churn_risk_scores on an interval design dedupes to 1 terminal row per customer
    # for BOTH DiscreteHazard and CoxPH
    sc_disc_iv = churn_risk_scores(model, design, horizon=90.0)
    assert len(sc_disc_iv.table) == design.canonical["id"].nunique()
    cox_iv = CoxPH(penalizer=0.1).fit(lm)
    sc_cox_iv = churn_risk_scores(cox_iv, design, horizon=90.0)
    assert len(sc_cox_iv.table) == design.canonical["id"].nunique()


# --- 2. Explicit horizon clock in churn_risk_scores (tenure vs forward) --------------------------


def test_churn_risk_scores_discrete_hazard_tenure_and_forward_clocks():
    """churn_risk_scores on DiscreteHazard honors horizon_clock='tenure' vs 'forward',
    distinguishes annual renewal proximity on the forward clock, and handles CoxPH forward clock."""
    design = _simulate_staggered_billing_dgp(seed=7, n_per_cycle=250, shift_anchors=True)
    model = DiscreteHazard(
        link="cloglog", baseline="constant", penalizer=0.01, renewal_tolerance=2.0
    ).fit(design)

    # Two active annual customers at snapshot 2025-01-01 with identical covariates (promo=0):
    # - near_ren: signed up 2024-01-15 -> next annual renewal 2025-01-15 (+14 days!)
    # - far_ren:  signed up 2024-07-01 -> next annual renewal 2025-07-01 (+181 days!)
    snap = pd.Timestamp("2025-01-01")
    score_df = pd.DataFrame(
        [
            ("near_ren", "2024-01-15", "2024-01-15", pd.NaT, "annual", 0),
            ("far_ren", "2024-07-01", "2024-07-01", pd.NaT, "annual", 0),
        ],
        columns=["id", "origin", "anchor", "churn_date", "billing_cycle", "promo"],
    )
    score_design = StudyDesign.from_event_dates(
        score_df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn_date",
        active_as_of=snap,
        billing_cycle_col="billing_cycle",
        cycle_anchor_col="anchor",
        covariate_cols=["promo", "billing_cycle"],
    )

    # Tenure clock (horizon=180 from signup): both have identical covariates & aligned anchor
    sc_ten = churn_risk_scores(model, score_design, horizon=180.0, horizon_clock="tenure")
    assert sc_ten.metadata["horizon_clock"] == "tenure"
    assert sc_ten.metadata["model_type"] == "DiscreteHazard"
    t_ten = sc_ten.table.set_index("id")
    np.testing.assert_allclose(
        t_ten["risk_score"].to_numpy(),
        1.0 - t_ten["survival_at_horizon"].to_numpy(),
        rtol=1e-12,
    )

    # Forward clock (next 30 days from 2025-01-01): near_ren hits its annual renewal in 14 days!
    sc_fwd = churn_risk_scores(model, score_design, horizon=30.0, horizon_clock="forward")
    assert sc_fwd.metadata["horizon_clock"] == "forward"
    t_fwd = sc_fwd.table.set_index("id")
    assert t_fwd.loc["near_ren", "risk_score"] > 5.0 * t_fwd.loc["far_ren", "risk_score"]
    assert (
        t_fwd.loc["near_ren", "survival_at_horizon"] < t_fwd.loc["far_ren", "survival_at_horizon"]
    )

    # Hand-verify near_ren forward survival against model.predict_survival
    sf_near = model.predict_survival(
        {"promo": 0}, billing_cycle="annual", origin="2024-01-15", cycle_anchor="2024-01-15"
    )
    c_near = sf_near.curve(sf_near.groups[0])
    t0_near = float((snap - pd.Timestamp("2024-01-15")).days)
    want_fwd = float(c_near.at(np.array([t0_near + 30.0]))[0][0]) / float(
        c_near.at(np.array([t0_near]))[0][0]
    )
    np.testing.assert_allclose(t_fwd.loc["near_ren", "survival_at_horizon"], want_fwd, rtol=1e-12)

    # CoxPH also supports horizon_clock="forward" and rejects future_schedule
    cox = CoxPH(strata=["billing_cycle"]).fit(design)
    sc_cox_fwd = churn_risk_scores(cox, score_design, horizon=30.0, horizon_clock="forward")
    assert sc_cox_fwd.metadata["horizon_clock"] == "forward"
    assert (sc_cox_fwd.table["survival_at_horizon"] > 0.0).all()

    with pytest.raises(TenureValidationError, match="future_schedule"):
        churn_risk_scores(
            cox, score_design, horizon=30.0, future_schedule=[("2025-02-01", "monthly")]
        )

    with pytest.raises(TenureValidationError, match="horizon_clock"):
        churn_risk_scores(model, score_design, horizon=30.0, horizon_clock="invalid")


# --- 3. Validation dispatch guards (concordance without horizon, cross_validate) -----------------


def test_validation_guards_for_discrete_hazard():
    """concordance requires horizon for DiscreteHazard; cross_validate gives clear guidance."""
    design = _simulate_staggered_billing_dgp(seed=3, n_per_cycle=120, shift_anchors=False)
    train, test = temporal_holdout(design, "2024-07-01")
    model = DiscreteHazard(baseline="constant", penalizer=0.01, renewal_tolerance=2.0).fit(train)

    with pytest.raises(TenureValidationError, match="horizon"):
        concordance(model, test)

    with pytest.raises(TenureValidationError, match="temporal_holdout"):
        cross_validate(lambda: DiscreteHazard(baseline="constant", penalizer=0.01), design, k=3)


# --- 4. T-23 Acceptance Benchmark: DiscreteHazard vs cadence-aware stratified CoxPH --------------


def test_benchmark_discrete_hazard_vs_cadence_aware_stratified_cox():
    """T-23 benchmark: on a mixed-cadence + off-cycle DGP with shifted renewal anchors,
    DiscreteHazard beats the cadence-aware baseline CoxPH(strata=['billing_cycle']) on out-of-time
    IBS over identical supported horizons, with strong C-index and low calibration error."""
    design = _simulate_staggered_billing_dgp(seed=42, n_per_cycle=550, shift_anchors=True)
    # Cutoff at 2024-07-01 (month 18): training spans up to 18 months; test has 6 months follow-up.
    train, test = temporal_holdout(design, "2024-07-01")

    disc = DiscreteHazard(
        link="cloglog", baseline="constant", penalizer=0.0, renewal_tolerance=2.0
    ).fit(train)
    cox_strata = CoxPH(strata=["billing_cycle"]).fit(train)

    # Evaluate both models on the EXACT SAME supported eval-clock grid
    eval_times = [30.0, 60.0, 90.0]
    ibs_disc = integrated_brier(disc, test, eval_times)
    ibs_cox = integrated_brier(cox_strata, test, eval_times)

    assert ibs_disc.metadata["model_type"] == "DiscreteHazard"
    # Phase-aware DiscreteHazard beats even cadence-stratified CoxPH on IBS!
    assert ibs_disc.estimate < ibs_cox.estimate

    # Per-time Brier, concordance, and calibration all run cleanly with strong accuracy
    b_disc = brier(disc, test, eval_times)
    assert len(b_disc.table) == len(eval_times)
    assert (b_disc.table["brier"] < 0.25).all()

    c_disc = concordance(disc, test, horizon=90.0)
    c_cox = concordance(cox_strata, test)
    assert c_disc.metadata["pair_restriction"] == "all"
    assert c_disc.estimate > 0.57
    assert c_disc.estimate > c_cox.estimate

    cal_disc = calibration(disc, test, horizon=90.0, n_bins=5)
    assert cal_disc.metadata["model_type"] == "DiscreteHazard"
    assert cal_disc.metadata["calibration_error"] < 0.08

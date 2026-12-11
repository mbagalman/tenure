"""Regression tests for bugs & scaling bottlenecks surfaced on real-world insurance data.

Covers:
1. churn_risk_scores(horizon_clock='forward') out-of-support NaN + TNR005 warning.
2. TNR007 k <= 0 renewal alignment when cycle_anchor_col is a renewal date inside the window.
3. TNR004 continuous float / high-cardinality numeric covariates no longer false-positive, plus
   time_unit scaling and updated remediation text.
4. StudyDesign zero-follow-up snapshot-day signup vs. pre-entry churner & TNR006 guidance.
5. Vectorized Gregorian calendar arithmetic parity with scalar calendar helpers.
6. Block-structured DiscreteHazard(baseline='period') parity with delayed-entry KM oracle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tenure as tn
from tenure._billing import (
    add_calendar_months,
    add_calendar_months_days,
    bracket_renewal_steps,
    decompose_timestamps,
    renewal_dates_in_window,
)
from tenure.audit.report import Status
from tenure.exceptions import TenureValidationError

# ---------------------------------------------------------------------------
# 1. churn_risk_scores out-of-support honesty
# ---------------------------------------------------------------------------


def test_churn_risk_scores_forward_past_support_returns_nan_and_warns() -> None:
    rng = np.random.default_rng(7)
    start = pd.Timestamp("2024-01-01")
    train_snap = pd.Timestamp("2024-09-01")  # ~244d max training tenure
    score_snap = pd.Timestamp("2025-06-01")  # veteran customers reach ~517d > 244d

    rows = []
    for i in range(180):
        origin = start + pd.to_timedelta(int(rng.integers(0, 60)), unit="D")
        plan = "pro" if i % 2 == 0 else "basic"
        # Churn clustered around 30d / 90d / 180d
        u = rng.random()
        if u < 0.25:
            churn = origin + pd.DateOffset(months=int(rng.choice([1, 2, 3, 4, 5, 6])))
        elif u < 0.35:
            churn = origin + pd.to_timedelta(int(rng.integers(10, 200)), unit="D")
        else:
            churn = pd.NaT
        rows.append(
            {
                "id": f"c{i}",
                "origin": origin,
                "churn": churn,
                "billing_cycle": "monthly",
                "plan": plan,
            }
        )
    df = pd.DataFrame(rows)

    d_train = tn.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=train_snap,
        includes_pre_entry_churners=True,
        billing_cycle_col="billing_cycle",
        covariate_cols=["plan"],
    )
    dh = tn.DiscreteHazard(link="cloglog", baseline="log_period", penalizer=0.01).fit(d_train)
    cox = tn.CoxPH(penalizer=0.01).fit(d_train)

    # Build a scoring cohort containing BOTH young (within support) and veteran (past support) rows.
    score_df = pd.DataFrame(
        [
            {
                "id": "young_1",
                "origin": pd.Timestamp("2025-04-01"),
                "churn": pd.NaT,
                "billing_cycle": "monthly",
                "plan": "basic",
            },
            {
                "id": "young_2",
                "origin": pd.Timestamp("2025-03-01"),
                "churn": pd.NaT,
                "billing_cycle": "monthly",
                "plan": "pro",
            },
            {
                "id": "veteran_1",
                "origin": pd.Timestamp("2024-01-15"),
                "churn": pd.NaT,
                "billing_cycle": "monthly",
                "plan": "basic",
            },
            {
                "id": "veteran_2",
                "origin": pd.Timestamp("2024-02-01"),
                "churn": pd.NaT,
                "billing_cycle": "monthly",
                "plan": "pro",
            },
        ]
    )
    d_score = tn.StudyDesign.from_event_dates(
        score_df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=score_snap,
        includes_pre_entry_churners=True,
        billing_cycle_col="billing_cycle",
        covariate_cols=["plan"],
    )

    with pytest.warns(UserWarning, match="survival_at_horizon and risk_score are NaN") as rec_dh:
        sc_dh = tn.churn_risk_scores(dh, d_score, horizon=90.0, horizon_clock="forward")
    assert any("TNR005" in str(w.message) for w in rec_dh)
    tbl_dh = sc_dh.table.set_index("id")
    assert sc_dh.metadata["n_past_support"] == 2
    # Young customers have finite risk; veterans past support MUST be NaN (never 0.0!)
    assert (
        np.isfinite(tbl_dh.loc["young_1", "risk_score"])
        and tbl_dh.loc["young_1", "risk_score"] > 0.0
    )
    assert np.isnan(tbl_dh.loc["veteran_1", "survival_at_horizon"])
    assert np.isnan(tbl_dh.loc["veteran_1", "risk_score"])
    assert np.isnan(tbl_dh.loc["veteran_1", "risk_percentile"])
    assert np.isnan(tbl_dh.loc["veteran_2", "risk_score"])

    with pytest.warns(UserWarning, match="time-invariant partial hazard") as rec_cox:
        sc_cox = tn.churn_risk_scores(cox, d_score, horizon=90.0, horizon_clock="forward")
    cox_msgs = [str(w.message) for w in rec_cox]
    assert any("TNR005" in m and "forward survival_at_horizon is NaN" in m for m in cox_msgs)
    assert all("DiscreteHazard" not in m for m in cox_msgs)
    tbl_cox = sc_cox.table.set_index("id")
    assert sc_cox.metadata["n_past_support"] == 2
    assert np.isfinite(tbl_cox.loc["young_1", "survival_at_horizon"])
    assert np.isnan(tbl_cox.loc["veteran_1", "survival_at_horizon"])
    assert np.isnan(tbl_cox.loc["veteran_2", "survival_at_horizon"])
    # Cox PH partial hazard remains finite even when forward survival is past support.
    assert np.isfinite(tbl_cox.loc["veteran_1", "risk_score"])


def test_cox_forward_scoring_rejects_mismatched_time_units() -> None:
    origin = pd.Timestamp("2024-01-01")
    churn_dates = origin + pd.to_timedelta(np.arange(3, 91, 3), unit="D")
    data = pd.DataFrame(
        {
            "id": range(40),
            "origin": origin,
            "churn": [*churn_dates, *([pd.NaT] * 10)],
            "plan": ["basic", "pro"] * 20,
        }
    )
    design_args = dict(
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of="2024-04-30",
        includes_pre_entry_churners=True,
        covariate_cols=["plan"],
    )
    days = tn.StudyDesign.from_event_dates(data, time_unit="day", **design_args)
    months = tn.StudyDesign.from_event_dates(data, time_unit="month", **design_args)
    model = tn.CoxPH().fit(days)

    with pytest.raises(TenureValidationError, match="model was fitted in 'day'.*uses 'month'"):
        tn.churn_risk_scores(model, months, horizon=30.0, horizon_clock="forward")

    day_scores = tn.churn_risk_scores(model, days, horizon=30.0)
    month_scores = tn.churn_risk_scores(model, months, horizon=30.0)
    pd.testing.assert_frame_equal(day_scores.table, month_scores.table)


# ---------------------------------------------------------------------------
# 2. TNR007 k <= 0 renewal alignment with in-window cycle_anchor_col
# ---------------------------------------------------------------------------


def test_tnr007_in_window_cycle_anchor_recognizes_k_zero_renewals() -> None:
    """When cycle_anchor_col is a renewal date inside the window (e.g. Date_last_renewal),
    lapses occurring ON anchor (k=0) or one cycle earlier (k=-1) must count as renewal-aligned."""
    rows = []
    window_start = pd.Timestamp("2020-01-01")
    snap = pd.Timestamp("2023-01-01")
    for i in range(120):
        # Legacy customers who signed up in 2017; first renewal inside window is 2020 + offset.
        origin = pd.Timestamp("2017-01-10") + pd.to_timedelta(i % 25, unit="D")
        # Anchor = the 2021 renewal date (strictly inside the observation window!)
        anchor_2021 = origin + pd.DateOffset(years=4)
        if i < 40:
            # Lapse ON anchor itself (k == 0!)
            churn = anchor_2021
        elif i < 70:
            # Lapse at 2020 renewal (k == -1 relative to anchor_2021!)
            churn = origin + pd.DateOffset(years=3)
        elif i < 80:
            # Genuine off-cycle lapse (120 days after 2020 renewal)
            churn = origin + pd.DateOffset(years=3) + pd.to_timedelta(120, unit="D")
        else:
            churn = pd.NaT
        rows.append(
            {
                "id": f"p{i}",
                "origin": origin,
                "last_renewal": anchor_2021,
                "churn": churn,
                "billing_cycle": "annual",
            }
        )
    df = pd.DataFrame(rows)
    design = tn.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=snap,
        event_observed_from=window_start,
        billing_cycle_col="billing_cycle",
        cycle_anchor_col="last_renewal",
    )
    rep = tn.audit(design)
    tnr007 = next(r for r in rep.results if r.check_id == "TNR007")
    assert tnr007.status is Status.PASS
    # All 70 renewal lapses (40 at k=0 + 30 at k=-1) must be classified as renewal events!
    assert tnr007.details["n_renewal_events"] == 70
    assert tnr007.details["n_off_cycle_events"] == 10


# ---------------------------------------------------------------------------
# 3. TNR004 continuous numeric covariates & time_unit scaling
# ---------------------------------------------------------------------------


def test_tnr004_skips_continuous_numeric_covariates_and_scales_delta_by_time_unit() -> None:
    rng = np.random.default_rng(123)
    n = 600
    origins = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 365, size=n), unit="D")
    # Correlated continuous covariates (no immortal time; higher values live longer)
    premium = np.round(200.0 + rng.uniform(0, 300, size=n), 2)
    age = np.round(25.0 + rng.uniform(0, 45, size=n), 1)
    # Give some discrete repeated float values with >=30 count only among longer-tenured rows
    premium[:50] = 499.99
    age[:50] = 65.0
    durations = rng.integers(10, 400, size=n)
    durations[:50] = rng.integers(250, 400, size=50)
    churns = pd.Series(origins) + pd.to_timedelta(durations, unit="D")
    snap = pd.Timestamp("2024-06-01")

    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "origin": origins,
            "churn": churns.where(churns <= snap, pd.NaT),
            "premium": premium,
            "age": age,
            "plan": rng.choice(["basic", "pro"], size=n),
        }
    )
    design = tn.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=snap,
        includes_pre_entry_churners=True,
        covariate_cols=["premium", "age", "plan"],
    )
    rep = tn.audit(design)
    tnr004 = next(r for r in rep.results if r.check_id == "TNR004")
    assert tnr004.status is Status.PASS

    # Genuine categorical immortal-time covariate MUST still trigger in time_unit="month" too!
    df["vip_after_2mo"] = np.where(durations >= 75, "vip", "regular")
    # Float-coded discrete indicator (e.g., 0.0/1.0 float64 after dropna()) must also be caught.
    df["vip_float_code"] = np.where(durations >= 75, 1.0, 0.0).astype(float)
    design_mo = tn.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=snap,
        includes_pre_entry_churners=True,
        time_unit="month",
        covariate_cols=["vip_after_2mo", "vip_float_code", "premium"],
    )
    rep_mo = tn.audit(design_mo)
    tnr004_mo = next(r for r in rep_mo.results if r.check_id == "TNR004")
    assert tnr004_mo.status is Status.WARN
    assert "vip_after_2mo" in tnr004_mo.details["covariates"]
    assert "vip_float_code" in tnr004_mo.details["covariates"]
    assert "premium" not in tnr004_mo.details["covariates"]
    assert "v0.3" not in tnr004_mo.remediation

    # Verify nullable float integer codes vs fractional floats directly on the helper.
    from tenure.audit.checks.tnr004_immortal_time import ImmortalTimeCheck

    assert not ImmortalTimeCheck._is_continuous_numeric(pd.Series([0.0, 1.0, np.nan]))
    assert ImmortalTimeCheck._is_continuous_numeric(pd.Series([499.99, 199.99, np.nan]))


# ---------------------------------------------------------------------------
# 4. StudyDesign zero-follow-up snapshot-day signup error vs pre-entry churner
# ---------------------------------------------------------------------------


def test_study_design_distinguishes_snapshot_day_signups_from_pre_entry_churners() -> None:
    snap = pd.Timestamp("2024-12-31")
    df_snap_signup = pd.DataFrame(
        [
            {"id": "a", "origin": pd.Timestamp("2022-06-01"), "churn": pd.NaT},
            {
                "id": "b",
                "origin": snap,
                "churn": pd.NaT,
            },  # signed up on snapshot day: entry==exit==0
        ]
    )
    with pytest.raises(TenureValidationError, match="zero observed follow-up"):
        tn.StudyDesign.from_event_dates(
            df_snap_signup,
            id_col="id",
            origin_col="origin",
            churn_date_col="churn",
            active_as_of=snap,
            event_observed_from="2023-01-01",
        )

    df_pre_entry = pd.DataFrame(
        [
            {"id": "a", "origin": pd.Timestamp("2022-06-01"), "churn": pd.NaT},
            {"id": "b", "origin": pd.Timestamp("2022-01-01"), "churn": pd.Timestamp("2022-12-01")},
        ]
    )
    with pytest.raises(TenureValidationError, match="pre-entry churners"):
        tn.StudyDesign.from_event_dates(
            df_pre_entry,
            id_col="id",
            origin_col="origin",
            churn_date_col="churn",
            active_as_of=snap,
            event_observed_from="2023-01-01",
        )


# ---------------------------------------------------------------------------
# 5. Vectorized Gregorian calendar arithmetic parity (month-end & leap days)
# ---------------------------------------------------------------------------


def test_vectorized_calendar_arithmetic_matches_scalar_reference() -> None:
    anchors = pd.Series(
        [
            pd.Timestamp("2020-01-31"),
            pd.Timestamp("2020-02-29"),
            pd.Timestamp("1980-10-25"),
            pd.Timestamp("2023-08-31 12:30:00"),
        ]
    )
    deltas = np.array([1, 12, 456, -6], dtype=np.int64)
    ay, am, ad, at, _ = decompose_timestamps(anchors)
    vec_days = add_calendar_months_days(ay, am, ad, at, deltas)

    for i, (anc, dm) in enumerate(zip(anchors, deltas, strict=True)):
        expected = add_calendar_months(anc, int(dm))
        exp_days = (expected - pd.Timestamp("1970-01-01")).total_seconds() / 86400.0
        assert abs(vec_days[i] - exp_days) < 1e-9

    # Verify bracket_renewal_steps exact count vs renewal_dates_in_window
    c_months = np.array([1, 12, 6, 3], dtype=np.int64)
    s_series = pd.Series(
        [
            pd.Timestamp("2020-01-31"),
            pd.Timestamp("2020-02-29"),
            pd.Timestamp("2015-11-01"),
            pd.Timestamp("2022-01-01"),
        ]
    )
    e_series = pd.Series(
        [
            pd.Timestamp("2021-02-28"),
            pd.Timestamp("2025-02-28"),
            pd.Timestamp("2018-12-01"),
            pd.Timestamp("2024-11-30"),
        ]
    )
    _, _, _, _, s_days = decompose_timestamps(s_series)
    _, _, _, _, e_days = decompose_timestamps(e_series)
    k_lo = bracket_renewal_steps(ay, am, ad, at, c_months, s_days, find="first_gt")
    k_hi = bracket_renewal_steps(ay, am, ad, at, c_months, e_days, find="last_le")
    for i in range(len(anchors)):
        scalar_n = len(
            renewal_dates_in_window(
                anchors.iat[i], int(c_months[i]), s_series.iat[i], e_series.iat[i]
            )
        )
        assert int(max(0, k_hi[i] - k_lo[i] + 1)) == scalar_n


# ---------------------------------------------------------------------------
# 6. Block-structured high-period DiscreteHazard parity with delayed-entry KM
# ---------------------------------------------------------------------------


def test_block_structured_period_baseline_matches_delayed_entry_km() -> None:
    """Block-structured _DesignMatrix for baseline='period' matches delayed-entry KM to 1e-8."""
    rng = np.random.default_rng(99)
    origin = pd.Timestamp("2020-01-01")
    rows = []
    for i in range(240):
        # Delayed entry at month 0, 2, or 4; events/censoring aligned on monthly boundaries
        entry_m = int(rng.choice([0, 2, 4]))
        entry_d = origin + pd.DateOffset(months=entry_m)
        # Ensure at least one event per observed month by simulating discrete hazard
        churn_d = pd.NaT
        for m in range(entry_m + 1, 13):
            if rng.random() < 0.14:
                churn_d = origin + pd.DateOffset(months=m)
                break
        rows.append({"id": f"s{i}", "origin": origin, "entry": entry_d, "churn": churn_d})
    df = pd.DataFrame(rows)
    design = tn.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        entry_col="entry",
        active_as_of=origin + pd.DateOffset(months=12),
    )
    km = tn.KaplanMeier().fit(design)
    dh = tn.DiscreteHazard(link="cloglog", baseline="period", penalizer=0.0).fit(design)
    sf = dh.predict_survival(origin=origin)

    for m in range(1, 13):
        t_days = float(((origin + pd.DateOffset(months=m)) - origin).days)
        s_km = float(km.survival_at([t_days])["survival"].iloc[0])
        s_dh = float(sf.survival_at([t_days])["survival"].iloc[0])
        assert abs(s_dh - s_km) < 1e-8


# ---------------------------------------------------------------------------
# 7. CoxPH.summary & direct baseline-lookup Cox scoring parity
# ---------------------------------------------------------------------------


def test_coxph_summary_and_direct_baseline_scoring_parity() -> None:
    """CoxPH.summary is backend-neutral and direct H0 scoring matches predict_survival_aligned."""
    from tenure.estimators.cox import (
        forward_survival_at_step,
        predict_survival_aligned,
        survival_at_step,
    )

    with pytest.raises(RuntimeError, match="not fitted"):
        _ = tn.CoxPH().summary

    rng = np.random.default_rng(2026)
    n = 240
    origins = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 180, size=n), unit="D")
    plan = rng.choice(["basic", "pro"], size=n)
    region = rng.choice(["north", "south"], size=n)
    price = np.round(10.0 + rng.uniform(0, 30, size=n), 2)
    dur = rng.integers(30, 500, size=n)
    snap = pd.Timestamp("2023-09-01")
    churn = pd.Series(origins) + pd.to_timedelta(dur, unit="D")
    df = pd.DataFrame(
        {
            "id": [f"u{i}" for i in range(n)],
            "origin": origins,
            "churn": churn.where(churn <= snap, pd.NaT),
            "plan": plan,
            "region": region,
            "price": price,
        }
    )
    design = tn.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=snap,
        event_observed_from="2022-03-01",
        covariate_cols=["plan", "region", "price"],
    )

    for strata in (None, ["plan"], ["plan", "region"]):
        cox = tn.CoxPH(alpha=0.10, penalizer=0.01, strata=strata).fit(design)
        s = cox.summary
        assert list(s.columns) == [
            "covariate",
            "coef",
            "se",
            "z",
            "p_value",
            "coef_ci_lower",
            "coef_ci_upper",
            "hazard_ratio",
            "hazard_ratio_ci_lower",
            "hazard_ratio_ci_upper",
        ]
        assert np.allclose(s["coef"].to_numpy(), cox.fitter.params_.to_numpy(), atol=1e-12)
        assert np.allclose(s["hazard_ratio"].to_numpy(), np.exp(s["coef"].to_numpy()), atol=1e-12)
        assert np.allclose(
            s["coef_ci_lower"].to_numpy(), cox.fitter.confidence_intervals_.iloc[:, 0].to_numpy()
        )
        assert np.allclose(
            s["coef_ci_upper"].to_numpy(), cox.fitter.confidence_intervals_.iloc[:, 1].to_numpy()
        )
        assert np.allclose(
            s["hazard_ratio_ci_lower"].to_numpy(),
            np.exp(s["coef_ci_lower"].to_numpy()),
            atol=1e-12,
        )
        assert np.allclose(
            s["hazard_ratio_ci_upper"].to_numpy(),
            np.exp(s["coef_ci_upper"].to_numpy()),
            atol=1e-12,
        )
        assert (s["hazard_ratio_ci_lower"] <= s["hazard_ratio"]).all()
        assert (s["hazard_ratio"] <= s["hazard_ratio_ci_upper"]).all()

        # Verify direct baseline scoring matches full predict_survival_aligned to 1e-12!
        enc = cox.encode_for_prediction(design)
        full = predict_survival_aligned(cox.fitter, enc)
        times = full.index.to_numpy(dtype=float)
        surv_mat = full.to_numpy(dtype=float)

        for t_eval in (0.0, 120.0, 300.0):
            fast = survival_at_step(cox.fitter, enc, t_eval)
            idx = int(np.searchsorted(times, t_eval, side="right")) - 1
            ref = surv_mat[idx, :] if idx >= 0 else np.ones(len(enc))
            assert np.allclose(fast, ref, atol=1e-12)

        t0 = np.linspace(10.0, float(times[-1]) - 50.0, len(enc))
        fast_fwd, n_past, _ = forward_survival_at_step(cox.fitter, enc, t0, 90.0)
        assert n_past == 0
        ref_fwd = np.empty(len(enc), dtype=float)
        for i in range(len(enc)):
            j0 = int(np.searchsorted(times, t0[i], side="right")) - 1
            j1 = int(np.searchsorted(times, t0[i] + 90.0, side="right")) - 1
            s0 = float(surv_mat[j0, i]) if j0 >= 0 else 1.0
            s1 = float(surv_mat[j1, i]) if j1 >= 0 else 1.0
            ref_fwd[i] = float(np.clip(s1 / s0, 0.0, 1.0)) if s0 > 0.0 else 0.0
        assert np.allclose(fast_fwd, ref_fwd, atol=1e-12)

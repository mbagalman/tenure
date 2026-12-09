"""Regression tests for the external code review of 2026-12-08 (findings verified first).

Each test fails on the code before the fix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tenure
from tenure import CoxPH, StudyDesign, TenureValidationError, TimeVaryingCox
from tenure.audit.checks.tnr006_event_history_gap import expected_churns_before_first
from tenure.audit.report import Status

SNAPSHOT = "2026-05-31"


def _plan_df(seed=0, n=1500):
    # Plans with clearly different churn, so a mis-encoded plan moves the score visibly.
    rng = np.random.default_rng(seed)
    plan = rng.choice(["basic", "premium", "standard"], size=n)
    mean = np.select([plan == "basic", plan == "premium"], [150.0, 450.0], 280.0)
    signup = pd.Series(
        pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.uniform(0, 500, n), unit="D")
    )
    churn = signup + pd.to_timedelta(rng.exponential(mean), unit="D")
    return pd.DataFrame(
        {
            "cid": [f"c{i}" for i in range(n)],
            "start": signup,
            "churn": churn.where(churn <= pd.Timestamp(SNAPSHOT)),
            "plan": plan,
        }
    )


def _design(df, **kwargs):
    return StudyDesign.from_event_dates(
        df,
        id_col="cid",
        origin_col="start",
        churn_date_col="churn",
        active_as_of=SNAPSHOT,
        covariate_cols=["plan"],
        **kwargs,
    )


# --- 1. Prediction encodes with the FITTED design's mappings ------------------------------------


def test_scoring_a_subset_without_the_baseline_level_matches_full_scores():
    df = _plan_df()
    cox = CoxPH().fit(_design(df))
    full = tenure.churn_risk_scores(cox, horizon=180.0).table.set_index("id")
    subset = _design(df[df["plan"] != "basic"])  # its own baseline would be "premium"
    part = tenure.churn_risk_scores(cox, subset, horizon=180.0).table.set_index("id")
    np.testing.assert_allclose(part["risk_score"], full.loc[part.index, "risk_score"], rtol=1e-12)
    np.testing.assert_allclose(
        part["survival_at_horizon"], full.loc[part.index, "survival_at_horizon"], rtol=1e-12
    )


def test_scoring_an_unseen_level_raises():
    df = _plan_df()
    cox = CoxPH().fit(_design(df))
    new = df.head(40).assign(plan="platinum")
    with pytest.raises(TenureValidationError, match="not seen at fit time"):
        tenure.churn_risk_scores(cox, _design(new), horizon=180.0)


def test_scoring_an_unseen_stratum_raises():
    df = _plan_df()
    strat = CoxPH(strata=["plan"]).fit(
        StudyDesign.from_event_dates(
            df.assign(age=np.random.default_rng(3).normal(40.0, 10.0, len(df))),
            id_col="cid",
            origin_col="start",
            churn_date_col="churn",
            active_as_of=SNAPSHOT,
            covariate_cols=["plan", "age"],
        )
    )
    new = df.head(40).assign(plan="platinum", age=1.0)
    other = StudyDesign.from_event_dates(
        new,
        id_col="cid",
        origin_col="start",
        churn_date_col="churn",
        active_as_of=SNAPSHOT,
        covariate_cols=["plan", "age"],
    )
    with pytest.raises(TenureValidationError, match="not seen at fit time"):
        tenure.churn_risk_scores(strat, other, horizon=180.0)


def test_scoring_a_design_missing_a_covariate_raises():
    df = _plan_df()
    cox = CoxPH().fit(_design(df))
    bare = StudyDesign.from_event_dates(
        df, id_col="cid", origin_col="start", churn_date_col="churn", active_as_of=SNAPSHOT
    )
    with pytest.raises(TenureValidationError, match="missing covariate"):
        tenure.churn_risk_scores(cox, bare, horizon=180.0)


def _tv_plan_design(n=400, seed=0):
    rng = np.random.default_rng(seed)
    origin = pd.Timestamp("2024-01-01")
    rows = []
    for i in range(n):
        plan = "premium" if i % 2 else "basic"
        life = rng.exponential(300.0 if plan == "premium" else 120.0)
        stop = min(life, 400.0)
        mid = stop / 2
        for start, end, event in [(0.0, mid, 0), (mid, stop, int(life <= 400.0))]:
            rows.append(
                {
                    "cid": i,
                    "origin": origin,
                    "start": origin + pd.to_timedelta(start, unit="D"),
                    "end": origin + pd.to_timedelta(end, unit="D"),
                    "event": event,
                    "plan": plan,
                }
            )
    return StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="cid",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["plan"],
    )


def test_time_varying_path_at_a_non_baseline_level_uses_that_level():
    # A one-customer path holding plan="premium" has its own mapping with premium as baseline;
    # encoded with it, premium was scored as the TRAINING baseline (basic).
    tv = TimeVaryingCox().fit(_tv_plan_design())
    origin = pd.Timestamp("2024-01-01")
    path = StudyDesign.from_intervals(
        pd.DataFrame(
            {
                "cid": [0],
                "origin": [origin],
                "start": [origin],
                "end": [origin + pd.to_timedelta(300, unit="D")],
                "event": [0],
                "plan": ["premium"],
            }
        ),
        id_col="cid",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["plan"],
    )
    t = 100.0
    got = float(tv.predict_survival(path).survival_at([t])["survival"].iloc[0])
    # Independent oracle: lifelines' baseline (step) x the partial hazard of plan_premium=1.
    fitter = tv.fitter
    bch = fitter.baseline_cumulative_hazard_.iloc[:, 0]
    h0 = float(bch[bch.index <= t].iloc[-1])
    log_ph = float(fitter.predict_log_partial_hazard(pd.DataFrame({"plan_premium": [1.0]})).iloc[0])
    assert got == pytest.approx(np.exp(-h0 * np.exp(log_ph)), rel=1e-9)


def test_time_varying_risk_scores_on_a_subset_match_full():
    design = _tv_plan_design()
    tv = TimeVaryingCox().fit(design)
    table = design.derive()
    premium_only = StudyDesign.from_intervals(
        table[table["plan"] == "premium"].assign(
            start=lambda d: d["origin"] + pd.to_timedelta(d["entry_tenure"], unit="D"),
            end=lambda d: d["origin"] + pd.to_timedelta(d["exit_tenure"], unit="D"),
        ),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["plan"],
    )
    sub = tv.risk_scores(premium_only)["risk_score"].to_numpy()
    full = tv.risk_scores()
    want = full.loc[table["plan"].to_numpy() == "premium", "risk_score"].to_numpy()
    np.testing.assert_allclose(sub, want, rtol=1e-9)


# --- 2. residual_ltv time-unit check for Cox; 7. unfitted Cox ------------------------------------


def test_residual_ltv_rejects_a_cox_time_unit_mismatch():
    df = _plan_df()
    cox = CoxPH().fit(_design(df))
    monthly = _design(df, time_unit="month")
    with pytest.raises(TenureValidationError, match="time_unit mismatch"):
        tenure.residual_ltv(cox, monthly, period_margin=10.0, horizon=12.0)


def test_residual_ltv_unfitted_cox_says_fit_first():
    with pytest.raises(RuntimeError, match="not fitted"):
        tenure.residual_ltv(CoxPH(), _design(_plan_df()), period_margin=10.0, horizon=30.0)


# --- 5. Input validation -----------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [float("nan"), float("inf"), 0.0, -5.0])
def test_scoring_rejects_bad_horizons(horizon):
    cox = CoxPH().fit(_design(_plan_df()))
    with pytest.raises(TenureValidationError, match="horizon"):
        tenure.churn_risk_scores(cox, horizon=horizon)


@pytest.mark.parametrize("rate", [-1.0, -2.0, float("nan")])
def test_ltv_rejects_bad_discount_rates(rate):
    km = tenure.KaplanMeier().fit(_design(_plan_df()))
    with pytest.raises(TenureValidationError, match="discount_rate"):
        tenure.survival_weighted_ltv(km, period_margin=10.0, horizon=365.0, discount_rate=rate)


def test_ltv_rejects_nan_horizon():
    km = tenure.KaplanMeier().fit(_design(_plan_df()))
    with pytest.raises(TenureValidationError, match="horizon"):
        tenure.survival_weighted_ltv(km, period_margin=10.0, horizon=float("nan"))


# --- 6. Dedup with a null origin -----------------------------------------------------------------


@pytest.mark.parametrize("policy", ["keep-first", "keep-most-recent"])
def test_dedup_with_a_null_origin_raises_instead_of_dropping_it(policy):
    dup = pd.DataFrame(
        {
            "cid": ["a", "a", "b"],
            "o": [pd.NaT, pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")],
            "c": [pd.NaT, pd.Timestamp("2025-06-01"), pd.NaT],
        }
    )
    with pytest.warns(UserWarning) if policy == "keep-most-recent" else _no_warning():
        with pytest.raises(TenureValidationError, match="null"):
            StudyDesign.from_event_dates(
                dup,
                id_col="cid",
                origin_col="o",
                churn_date_col="c",
                active_as_of="2026-01-01",
                dedup_policy=policy,
            )


class _no_warning:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --- 3 / 4 / 8. TNR006 ---------------------------------------------------------------------------


def test_tnr006_with_too_few_churns_is_not_evaluated():
    df = _plan_df()
    few = df[df["churn"].isna() | (df.index < 5)]
    report = tenure.audit(_design(few, analysis_start="2024-01-01"))
    ids = [r.check_id for r in report.not_evaluated]
    assert "TNR006" in ids
    assert "TNR006" not in {r.check_id for r in report.passes}


def test_tnr006_snapshot_calendar_does_not_claim_a_contradiction():
    rng = np.random.default_rng(0)
    month = 30.4375
    n = 3000
    snap = pd.Timestamp(SNAPSHOT)
    df = pd.DataFrame(
        {
            "cid": range(n),
            "start": snap - pd.to_timedelta(rng.integers(1, 73, n) * month, unit="D"),
            "churn": pd.to_datetime(np.where(rng.random(n) < 0.05, snap, pd.NaT)),
        }
    )
    design = StudyDesign.from_event_dates(
        df,
        id_col="cid",
        origin_col="start",
        churn_date_col="churn",
        active_as_of=snap,
        time_unit="month",
        includes_pre_entry_churners=True,
    )
    result = next(r for r in tenure.audit(design).results if r.check_id == "TNR006")
    assert result.status is Status.WARN
    assert "neither confirm nor contradict" in result.message
    assert "This contradicts" not in result.message


def test_tnr006_counts_same_day_churns():
    # Window cut at 2025-01-01; the ONLY churn is same-day cancellation (30% of signups).
    # Pre-cut signups were exposed to that day-0 hazard and none of theirs were recorded, so
    # E ~ 0.3 x (pre-cut signups). Same-day churns used to have an empty risk set (E = 0).
    rng = np.random.default_rng(1)
    n = 4000
    signup = pd.Series(
        pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    )
    same_day = rng.random(n) < 0.3
    df = pd.DataFrame({"cid": range(n), "start": signup, "churn": signup.where(same_day)})
    cut = pd.Timestamp("2025-01-01")
    df = df[~(df["churn"] < cut)]  # churns before the cut were never recorded
    design = StudyDesign.from_event_dates(
        df, id_col="cid", origin_col="start", churn_date_col="churn", active_as_of=SNAPSHOT
    )
    stat = expected_churns_before_first(design)
    n_pre = int((df["start"] < cut).sum())
    assert stat["expected"] == pytest.approx(0.3 * n_pre, rel=0.1)

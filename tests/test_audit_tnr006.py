"""TNR006: a window cut detected from the data -- no churn before a date when churn was expected.

Semantics pinned three ways: (1) the $10 demo's window cut is found and pointed at the right
date, (2) under complete records the statistic is ~Exp(1) so the check stays quiet across seeds
(no crying wolf, including a declining hazard and a young business), (3) the expected-churn count
matches the known truth (constant hazard x pre-cut person-time) -- an oracle independent of the
implementation's Nelson-Aalen arithmetic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import tenure
from tenure.audit.checks.tnr006_event_history_gap import expected_churns_before_first
from tenure.audit.report import Status

SNAPSHOT = pd.Timestamp("2026-05-31")


def _demo(trunc=True, **kwargs):
    df = tenure.load_svod_demo(with_left_truncation=trunc)
    return tenure.StudyDesign.from_event_dates(
        df,
        id_col="customer_id",
        origin_col="signup_date",
        churn_date_col="churn_date",
        active_as_of="2026-05-31",
        **kwargs,
    )


def _tnr006(design, strictness="block"):
    report = tenure.audit(design, strictness=strictness)
    return next(r for r in report.results if r.check_id == "TNR006")


def _synthetic(seed, *, shape=1.0, scale=365.0, cut=None, n=3000):
    rng = np.random.default_rng(seed)
    signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.uniform(0, 1500, n), unit="D")
    churn = signup + pd.to_timedelta(scale * rng.weibull(shape, n), unit="D")
    churn = churn.where(churn <= SNAPSHOT)
    df = pd.DataFrame({"id": range(n), "signup": signup, "churn": churn})
    if cut is not None:  # a window cut: churns before `cut` were never recorded
        df = df[~(df["churn"] < cut)]
    return df


def _design(df, **kwargs):
    return tenure.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="signup",
        churn_date_col="churn",
        active_as_of=SNAPSHOT,
        **kwargs,
    )


def test_finds_the_demo_window_cut_and_names_the_date():
    result = _tnr006(_demo())
    assert result.status is Status.WARN
    assert result.details["first_churn_date"] == "2024-01-01"
    assert result.details["n_active_before"] == 784
    assert result.details["expected"] > 100  # hundreds of missing churns, not a near miss
    assert "event_observed_from='2024-01-01'" in result.remediation


def test_warns_even_against_an_attestation_the_data_contradicts():
    result = _tnr006(_demo(analysis_start="2024-01-01", includes_pre_entry_churners=True))
    assert result.status is Status.WARN
    assert "contradicts the declaration includes_pre_entry_churners=True" in result.message


def test_never_blocks():
    design = _demo()
    report = tenure.audit(design, strictness="block")  # no raise
    assert report.ok


def test_delayed_entry_at_the_cut_passes():
    result = _tnr006(_demo(event_observed_from="2024-01-01"))
    assert result.status is Status.PASS


def test_complete_history_demo_passes():
    assert _tnr006(_demo(trunc=False)).status is Status.PASS


def test_quiet_under_complete_records_across_seeds():
    # Constant, declining (shape 0.6) and rising (shape 1.5) hazards; complete history.
    for shape in (1.0, 0.6, 1.5):
        for seed in range(15):
            stat = expected_churns_before_first(_design(_synthetic(seed, shape=shape)))
            assert stat["p_value"] >= 1e-3, (shape, seed, stat)


def test_expected_count_matches_known_truth():
    # Exponential lifetimes (constant hazard 1/365 per day) with a cut at 2024-01-01: the missing
    # churns' expectation is hazard x person-time observed before the first recorded churn.
    df = _synthetic(0, cut=pd.Timestamp("2024-01-01"), n=20000)
    design = _design(df)
    stat = expected_churns_before_first(design)
    first = pd.Timestamp(stat["first_churn_date"])
    pre_end = np.minimum(
        df["churn"].fillna(SNAPSHOT).to_numpy("datetime64[ns]"), np.datetime64(first)
    )
    person_days = (pre_end - df["signup"].to_numpy("datetime64[ns]")) / np.timedelta64(1, "D")
    truth = float(np.clip(person_days, 0, None).sum()) / 365.0
    assert abs(stat["expected"] / truth - 1) < 0.05


def _snapshot_label_table(seed=0, n=5000):
    # A "churned in the last month" flag: every exit is stamped on the snapshot date, tenures are
    # whole months -- the shape of the classic Telco table. Ties everywhere, all on one date.
    rng = np.random.default_rng(seed)
    month = 30.4375
    tenure_months = rng.integers(1, 73, n)
    df = pd.DataFrame(
        {
            "id": range(n),
            "signup": SNAPSHOT - pd.to_timedelta(tenure_months * month, unit="D"),
            "churn": np.where(rng.random(n) < 0.05, SNAPSHOT, pd.NaT),
        }
    )
    df["churn"] = pd.to_datetime(df["churn"])
    return df, month


def test_snapshot_label_read_as_full_history_warns():
    df, _ = _snapshot_label_table()
    result = _tnr006(_design(df, time_unit="month"))
    assert result.status is Status.WARN
    assert result.details["first_churn_date"] == str(SNAPSHOT.date())
    # The calendar is reconstructed: the check says it cannot tell a recent-window label from
    # lost dates, rather than asserting a window cut.
    assert result.details["single_exit_date"] is True
    assert "the data cannot say which" in result.message


def test_real_calendar_is_not_flagged_as_single_exit_date():
    assert _tnr006(_demo()).details["single_exit_date"] is False


def test_interval_design_with_single_date_churns_flags_single_exit_date():
    # Intermediate intervals end on earlier switch dates (event=0), while every recorded churn
    # (event=1) lands on the single snapshot date: TNR006 must flag single_exit_date=True
    # (matching TNR007) instead of diagnosing a window cut.
    rows = []
    snap = pd.Timestamp("2025-01-01")
    for i in range(200):
        origin = pd.Timestamp("2022-01-01") + pd.to_timedelta((i % 5) * 60, unit="D")
        mid = origin + pd.to_timedelta(180, unit="D")
        rows.append(
            {
                "id": f"c{i}",
                "origin": origin,
                "start": origin,
                "stop": mid,
                "event": 0,
                "plan": "basic",
            }
        )
        rows.append(
            {
                "id": f"c{i}",
                "origin": origin,
                "start": mid,
                "stop": snap,
                "event": 1 if (i % 4 == 0) else 0,
                "plan": "pro",
            }
        )
    design = tenure.StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="stop",
        event_col="event",
        covariate_cols=["plan"],
    )
    result = _tnr006(design)
    assert result.status is Status.WARN
    assert result.details["single_exit_date"] is True
    assert "the data cannot say which" in result.message


def test_snapshot_label_with_delayed_entry_passes_churns_on_the_date_are_not_before_it():
    # Observed only in the last month: no exposure before the churn date except that month, and
    # churns ON the date must not count as "expected before" it (the H(t-) boundary).
    df, month = _snapshot_label_table()
    design = _design(
        df, time_unit="month", event_observed_from=SNAPSHOT - pd.to_timedelta(month, unit="D")
    )
    stat = expected_churns_before_first(design)
    assert stat["expected"] < 1e-9
    assert _tnr006(design).status is Status.PASS


def test_too_few_churns_is_reported_not_silently_passed():
    df = _synthetic(0, n=3000)
    df = df[df["churn"].isna() | (df.index < 5)]  # keep only a handful of churners
    report = tenure.audit(_design(df))
    result = next(r for r in report.not_evaluated if r.check_id == "TNR006")
    assert result.status is Status.NOT_EVALUATED
    assert "too few churns" in result.message


def test_interval_designs_are_checked_without_error():
    rows = []
    for i in range(40):
        origin = pd.Timestamp("2025-01-01") + pd.to_timedelta(i, unit="D")
        mid = origin + pd.to_timedelta(30, unit="D")
        end = origin + pd.to_timedelta(60 + i, unit="D")
        rows += [
            {"id": i, "origin": origin, "start": origin, "end": mid, "event": 0},
            {"id": i, "origin": origin, "start": mid, "end": end, "event": int(i % 2 == 0)},
        ]
    design = tenure.StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
    )
    assert _tnr006(design).status in (Status.PASS, Status.WARN)

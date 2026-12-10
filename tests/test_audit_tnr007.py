"""Tests for TNR007: exposure-aware billing-cycle clustering & renewal alignment (T-22)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import tenure
from tenure import StudyDesign
from tenure.audit.report import Status


def _by_id(report):
    return {r.check_id: r for r in [*report.results, *report.not_evaluated]}


def _billing_cohort(*, seed: int = 10, shift_days: int = 0, declare_cycle: bool = False):
    """Mixed monthly/quarterly/annual cohort with strong renewal-boundary churn (optionally shifted
    by ``shift_days`` to simulate a dunning/grace lag)."""
    rng = np.random.default_rng(seed)
    snap = pd.Timestamp("2025-01-01")
    rows = []
    cid = 0
    for cyc, c_m, p_ren in [("monthly", 1, 0.08), ("quarterly", 3, 0.18), ("annual", 12, 0.30)]:
        for _ in range(180):
            cid += 1
            origin = pd.Timestamp("2024-01-01") + pd.to_timedelta(
                int(rng.integers(0, 28)), unit="D"
            )
            churn = pd.NaT
            for m in range(1, 13):
                b_lo = origin + pd.DateOffset(months=m - 1)
                b_hi = origin + pd.DateOffset(months=m)
                if b_lo >= snap:
                    break
                if rng.random() < 0.01:
                    cand = b_lo + pd.to_timedelta(int(rng.integers(5, 22)), unit="D")
                    if cand <= snap:
                        churn = cand
                    break
                if m % c_m == 0 and rng.random() < p_ren:
                    cand = b_hi + pd.to_timedelta(shift_days, unit="D")
                    if cand <= snap:
                        churn = cand
                    break
            rows.append({"id": cid, "origin": origin, "churn": churn, "billing_cycle": cyc})

    df = pd.DataFrame(rows)
    kwargs = {"billing_cycle_col": "billing_cycle"} if declare_cycle else {}
    return StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=snap,
        analysis_start="2024-01-01",
        **kwargs,
    )


def test_tnr007_passes_on_smooth_continuous_cohort_with_and_without_delayed_entry():
    """Clean-cohort invariant: smooth continuous Weibull churn passes TNR007 cleanly."""
    for with_trunc in (False, True):
        df = tenure.load_svod_demo(with_left_truncation=with_trunc, seed=0)
        design = StudyDesign.from_event_dates(
            df,
            id_col="customer_id",
            origin_col="signup_date",
            churn_date_col="churn_date",
            active_as_of="2026-05-31",
            analysis_start="2024-01-01",
            event_observed_from="2024-01-01" if with_trunc else None,
        )
        rep = tenure.audit(design, strictness="block")
        r = _by_id(rep)["TNR007"]
        assert r.status is Status.PASS
        assert r.details["mode"] == "undeclared"


def test_tnr007_warns_undeclared_renewal_clustering_and_never_blocks():
    """Undeclared renewal spikes trigger TNR007 WARN (and never block)."""
    design = _billing_cohort(seed=10, shift_days=0, declare_cycle=False)
    rep = tenure.audit(design, strictness="block")  # must not raise AuditBlockedError
    assert rep.ok
    r = _by_id(rep)["TNR007"]
    assert r.status is Status.WARN
    assert r.details["mode"] == "undeclared"
    assert r.details["enrichment_lift"] >= 1.75
    assert "billing_cycle_col" in r.remediation


def test_tnr007_passes_declared_aligned_schedule_and_reports_split():
    """When billing_cycle_col is declared and aligned, TNR007 PASSES and reports renewal split."""
    design = _billing_cohort(seed=10, shift_days=0, declare_cycle=True)
    rep = tenure.audit(design, strictness="block")
    assert rep.clean
    r = _by_id(rep)["TNR007"]
    assert r.status is Status.PASS
    assert r.details["mode"] == "declared"
    assert r.details["n_opportunities"] >= 15
    assert r.details["renewal_event_share"] > 0.60


def test_tnr007_warns_on_systematic_schedule_shift_dunning_lag():
    """A systematic +7-day dunning/grace lag after declared renewal triggers TNR007 WARN."""
    design = _billing_cohort(seed=10, shift_days=7, declare_cycle=True)
    rep = tenure.audit(design, strictness="block")
    assert rep.ok  # warn-only, never blocks
    r = _by_id(rep)["TNR007"]
    assert r.status is Status.WARN
    assert r.details["mode"] == "declared"
    assert 5 <= r.details["suspected_shift_days"] <= 9
    assert r.details["shift_p_value"] >= r.details["shift_p_value_raw"]
    assert "renewal_tolerance" in r.remediation


def test_tnr007_not_evaluated_on_small_sample_single_exit_date_and_no_opportunities():
    """TNR007 returns NOT_EVALUATED when schedule alignment cannot be tested."""
    # 1. Too few events (< 20)
    base = pd.Timestamp("2024-01-01")
    df_small = pd.DataFrame(
        {
            "id": range(10),
            "origin": [base] * 10,
            "churn": [base + pd.DateOffset(months=1)] * 5 + [pd.NaT] * 5,
        }
    )
    d_small = StudyDesign.from_event_dates(
        df_small,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of="2024-06-01",
    )
    r_small = _by_id(tenure.audit(d_small))["TNR007"]
    assert r_small.status is Status.NOT_EVALUATED
    assert r_small.details["reason"] == "too_few_events"

    # 2. Single-snapshot exit calendar (all churns on one calendar date)
    rng = np.random.default_rng(1)
    n = 60
    snap = pd.Timestamp("2025-01-01")
    origins = [
        pd.Timestamp("2024-01-01") + pd.to_timedelta(int(d), unit="D")
        for d in rng.integers(0, 300, size=n)
    ]
    df_single = pd.DataFrame(
        {
            "id": range(n),
            "origin": origins,
            "churn": [snap if i < 30 else pd.NaT for i in range(n)],
        }
    )
    d_single = StudyDesign.from_event_dates(
        df_single,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=snap,
    )
    r_single = _by_id(tenure.audit(d_single))["TNR007"]
    assert r_single.status is Status.NOT_EVALUATED
    assert r_single.details["reason"] == "single_exit_date"

    # 3. Declared annual accounts followed for only 6 months -> 0 renewal opportunities
    df_ann = pd.DataFrame(
        {
            "id": range(60),
            "origin": [base] * 60,
            "churn": [
                base + pd.to_timedelta(int(d), unit="D") if i < 30 else pd.NaT
                for i, d in enumerate(rng.integers(10, 170, size=60))
            ],
            "billing_cycle": ["annual"] * 60,
        }
    )
    d_ann = StudyDesign.from_event_dates(
        df_ann,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of="2024-07-01",
        billing_cycle_col="billing_cycle",
    )
    r_ann = _by_id(tenure.audit(d_ann))["TNR007"]
    assert r_ann.status is Status.NOT_EVALUATED
    assert r_ann.details["reason"] == "too_few_opportunities"


def test_tnr007_guards_against_calendar_day_of_month_date_heaping():
    """CRM month-start rounding (churn dates heaped on day 1 while signups spread across days
    1..28) returns NOT_EVALUATED instead of falsely warning about billing-cycle clustering."""
    rng = np.random.default_rng(5)
    n = 200
    snap = pd.Timestamp("2025-01-01")
    rows = []
    for i in range(n):
        origin = pd.Timestamp("2024-01-01") + pd.to_timedelta(int(rng.integers(0, 28)), unit="D")
        if i < 90:
            # Rounded to the 1st of a later calendar month regardless of signup day!
            mo = int(rng.integers(2, 13))
            churn = pd.Timestamp(f"2024-{mo:02d}-01")
        else:
            churn = pd.NaT
        rows.append({"id": i, "origin": origin, "churn": churn})

    design = StudyDesign.from_event_dates(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=snap,
        analysis_start="2024-01-01",
    )
    r = _by_id(tenure.audit(design))["TNR007"]
    assert r.status is Status.NOT_EVALUATED
    assert r.details["reason"] == "date_heaping"
    assert r.details["heaped_day_of_month"] == 1

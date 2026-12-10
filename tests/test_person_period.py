"""T-19 tests: renewal-aware person-period expansion and exact two-component likelihood.

Verifies exact event conservation, exact calendar exposure conservation, delayed entry,
month-end/leap-day alignment, renewal tolerance, exact-on-renewal & mid-period cadence switches,
and exact splitting invariance + hand-computed oracles for both ``cloglog`` and ``logit`` links.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import tenure
from tenure import StudyDesign, TenureValidationError
from tenure.estimators._person_period import (
    discrete_log_likelihood,
    expand_person_period,
    row_hazard,
)


def _total_off_cycle_days(pp_df: pd.DataFrame, cid) -> float:
    sub = pp_df[(pp_df["id"] == cid) & (pp_df["is_renewal_period"] == 0)]
    return float((sub["period_end"] - sub["period_start"]).dt.total_seconds().sum() / 86400.0)


# --- 1. Exact conservation & calendar alignment across mixed cadences --------------------------


@pytest.mark.parametrize("time_unit", ["day", "week", "month"])
def test_mixed_cadences_exact_renewals_and_exposure_across_time_units(time_unit):
    # Test all 4 cadences + month-end Jan 31 clamping + leap-day Feb 29 annual across all
    # StudyDesign time_units (including float round-off from 'month' and 'week').
    df = pd.DataFrame(
        {
            "id": ["m_jan31", "q_std", "s_std", "a_leap"],
            "signup": ["2024-01-31", "2024-01-15", "2024-01-01", "2024-02-29"],
            "churn": ["2024-04-30", None, "2024-07-01", "2025-02-28"],
            "cycle": ["monthly", "quarterly", "semiannual", "annual"],
        }
    )
    snap = pd.Timestamp("2025-03-15")
    design = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="signup",
        churn_date_col="churn",
        active_as_of=snap,
        billing_cycle_col="cycle",
        time_unit=time_unit,
    )
    pp = expand_person_period(design, base_period="month", renewal_tolerance=0.0)
    t = pp.table

    # Event conservation: exactly 3 churns, all on scheduled renewals (0 off-cycle)
    assert int(t["event"].sum()) == 3
    assert int(t["is_off_cycle_event"].sum()) == 0

    # Monthly Jan 31 -> renewals Feb 29 (0), Mar 31 (0), Apr 30 (1)
    m_ren = t[(t["id"] == "m_jan31") & (t["is_renewal_period"] == 1)]
    assert m_ren["period_end"].tolist() == [
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-31"),
        pd.Timestamp("2024-04-30"),
    ]
    assert m_ren["event"].tolist() == [0, 0, 1]
    assert m_ren["period"].tolist() == [1, 2, 3]
    assert _total_off_cycle_days(t, "m_jan31") == pytest.approx(90.0)

    # Quarterly Jan 15 active through 2025-03-15 -> Apr 15, Jul 15, Oct 15, Jan 15 (4 renewals)
    q_ren = t[(t["id"] == "q_std") & (t["is_renewal_period"] == 1)]
    assert q_ren["period_end"].tolist() == [
        pd.Timestamp("2024-04-15"),
        pd.Timestamp("2024-07-15"),
        pd.Timestamp("2024-10-15"),
        pd.Timestamp("2025-01-15"),
    ]
    assert q_ren["event"].tolist() == [0, 0, 0, 0]
    assert _total_off_cycle_days(t, "q_std") == pytest.approx(
        (snap - pd.Timestamp("2024-01-15")).days
    )

    # Semiannual Jan 1 churns on Jul 1 -> 1 renewal on Jul 1 (period 6, event=1)
    s_ren = t[(t["id"] == "s_std") & (t["is_renewal_period"] == 1)]
    assert s_ren["period_end"].tolist() == [pd.Timestamp("2024-07-01")]
    assert s_ren["period"].tolist() == [6]
    assert s_ren["event"].tolist() == [1]

    # Annual Feb 29 (leap day) churns on 2025-02-28 -> clamped renewal (period 12, event=1)
    a_ren = t[(t["id"] == "a_leap") & (t["is_renewal_period"] == 1)]
    assert a_ren["period_end"].tolist() == [pd.Timestamp("2025-02-28")]
    assert a_ren["period"].tolist() == [12]
    assert a_ren["event"].tolist() == [1]


# --- 2. Delayed entry, mid-period switches, exact-on-renewal switches --------------------------


def test_delayed_entry_omits_pre_entry_periods_and_respects_strict_entry_boundary():
    df = pd.DataFrame(
        {
            "id": ["mid_entry", "exact_entry"],
            "signup": ["2024-01-01", "2024-01-01"],
            # mid_entry enters Apr 15 (mid-period 4); exact_entry enters May 1 (exact renewal 4)
            "entry": ["2024-04-15", "2024-05-01"],
            "churn": [None, None],
            "cycle": ["monthly", "monthly"],
        }
    )
    design = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="signup",
        churn_date_col="churn",
        entry_col="entry",
        active_as_of="2024-07-01",
        billing_cycle_col="cycle",
    )
    t = expand_person_period(design).table

    # mid_entry: periods 1..3 absent; P4 partial 16/30; renewals May 1, Jun 1, Jul 1
    mid = t[t["id"] == "mid_entry"]
    assert mid["period"].min() == 4
    p4_off = mid[(mid["period"] == 4) & (mid["is_renewal_period"] == 0)]
    assert float(p4_off["exposure"].iloc[0]) == pytest.approx(16.0 / 30.0)
    assert mid[mid["is_renewal_period"] == 1]["period_end"].tolist() == [
        pd.Timestamp("2024-05-01"),
        pd.Timestamp("2024-06-01"),
        pd.Timestamp("2024-07-01"),
    ]
    assert _total_off_cycle_days(t, "mid_entry") == pytest.approx(77.0)

    # exact_entry enters ON May 1 -> May 1 renewal is NOT observed (entry < r); starts period 5
    ex = t[t["id"] == "exact_entry"]
    assert ex["period"].min() == 5
    assert ex[ex["is_renewal_period"] == 1]["period_end"].tolist() == [
        pd.Timestamp("2024-06-01"),
        pd.Timestamp("2024-07-01"),
    ]
    assert _total_off_cycle_days(t, "exact_entry") == pytest.approx(61.0)


def test_mid_period_and_exact_on_renewal_cadence_switches_conserve_exposure_and_renewals():
    rows = [
        # Cust mid_sw: monthly Jan 1 -> switches to annual mid-period Apr 15 -> exits May 1 next yr
        {
            "id": "mid_sw",
            "origin": "2024-01-01",
            "start": "2024-01-01",
            "end": "2024-04-15",
            "event": 0,
            "cycle": "monthly",
        },
        {
            "id": "mid_sw",
            "origin": "2024-01-01",
            "start": "2024-04-15",
            "end": "2025-05-01",
            "event": 0,
            "cycle": "annual",
        },
        # Cust exact_sw: monthly Jan 31 -> switches to annual ON Apr 30 renewal,
        # then churns Apr 30 next year
        {
            "id": "exact_sw",
            "origin": "2024-01-31",
            "start": "2024-01-31",
            "end": "2024-04-30",
            "event": 0,
            "cycle": "monthly",
        },
        {
            "id": "exact_sw",
            "origin": "2024-01-31",
            "start": "2024-04-30",
            "end": "2025-04-30",
            "event": 1,
            "cycle": "annual",
        },
    ]
    design = StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        billing_cycle_col="cycle",
    )
    t = expand_person_period(design, renewal_tolerance=0.0).table

    # mid_sw: Period 4 splits into 14/30 (monthly) + 16/30 (annual) == 1.0 exact!
    m_p4 = t[(t["id"] == "mid_sw") & (t["period"] == 4) & (t["is_renewal_period"] == 0)]
    assert m_p4["exposure"].tolist() == pytest.approx([14.0 / 30.0, 16.0 / 30.0])
    assert m_p4["exposure"].sum() == pytest.approx(1.0)
    assert t[(t["id"] == "mid_sw") & (t["is_renewal_period"] == 1)]["period_end"].tolist() == [
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-03-01"),
        pd.Timestamp("2024-04-01"),
        pd.Timestamp("2025-04-15"),
    ]
    assert _total_off_cycle_days(t, "mid_sw") == pytest.approx(
        (pd.Timestamp("2025-05-01") - pd.Timestamp("2024-01-01")).days
    )

    # exact_sw: Apr 30 renewal appears ONCE (not double-counted); Apr 30 2025 has event=1
    ex_ren = t[(t["id"] == "exact_sw") & (t["is_renewal_period"] == 1)]
    assert ex_ren["period_end"].tolist() == [
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-31"),
        pd.Timestamp("2024-04-30"),
        pd.Timestamp("2025-04-30"),
    ]
    assert ex_ren["event"].tolist() == [0, 0, 0, 1]
    assert int(t[t["id"] == "exact_sw"]["event"].sum()) == 1


# --- 3. Renewal tolerance, off-cycle churn, same-day churn, snapshot-day signup ---------------


def test_renewal_tolerance_and_off_cycle_classification():
    # Annual anchor 2024-01-01 -> scheduled renewal 2025-01-01.
    df = pd.DataFrame(
        {
            "id": ["pre_tol", "post_tol", "off_cycle", "day1", "same_day", "snap_signup"],
            "signup": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-01",
                "2024-01-01",
                "2024-06-01",
                "2025-02-01",
            ],
            "churn": [
                "2024-12-30",  # 2d before renewal -> renewal churn
                "2025-01-03",  # 2d after renewal (lag) -> renewal churn; off-cycle stops at Jan 1
                "2024-07-15",  # mid-year -> off-cycle churn
                "2024-01-02",  # 1d after signup -> off-cycle (never misattributed to signup)
                "2024-06-01",  # same-day churn -> off-cycle, exposure=0.0
                None,  # signed up ON active_as_of -> 0 rows
            ],
            "cycle": ["annual", "annual", "annual", "monthly", "monthly", "monthly"],
        }
    )
    design = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="signup",
        churn_date_col="churn",
        active_as_of="2025-02-01",
        billing_cycle_col="cycle",
    )
    t = expand_person_period(design, renewal_tolerance=3.0).table

    # Total events conserved: 5 churns
    assert int(t["event"].sum()) == 5
    # snap_signup has 0 observed exposure -> 0 rows emitted
    assert "snap_signup" not in set(t["id"])

    # pre_tol: attributed to 2025-01-01 renewal
    pre = t[(t["id"] == "pre_tol") & (t["event"] == 1)]
    assert len(pre) == 1 and int(pre["is_renewal_period"].iloc[0]) == 1
    assert pre["period_end"].iloc[0] == pd.Timestamp("2025-01-01")
    assert not bool(pre["is_off_cycle_event"].iloc[0])

    # post_tol: attributed to 2025-01-01 renewal; off-cycle capped at 2025-01-01 (366d in 2024)
    post = t[(t["id"] == "post_tol") & (t["event"] == 1)]
    assert len(post) == 1 and int(post["is_renewal_period"].iloc[0]) == 1
    assert post["period_end"].iloc[0] == pd.Timestamp("2025-01-01")
    assert _total_off_cycle_days(t, "post_tol") == pytest.approx(366.0)

    # off_cycle: true mid-year churn in period 7 (exposure 14/31)
    oc = t[(t["id"] == "off_cycle") & (t["event"] == 1)]
    assert len(oc) == 1 and int(oc["is_renewal_period"].iloc[0]) == 0
    assert bool(oc["is_off_cycle_event"].iloc[0]) is True
    assert int(oc["period"].iloc[0]) == 7
    assert int(oc["cycle_period"].iloc[0]) == 7
    assert float(oc["exposure"].iloc[0]) == pytest.approx(14.0 / 31.0)

    # day1: off-cycle churn (NOT attributed to signup anchor!)
    d1 = t[(t["id"] == "day1") & (t["event"] == 1)]
    assert int(d1["is_renewal_period"].iloc[0]) == 0
    assert bool(d1["is_off_cycle_event"].iloc[0]) is True

    # same_day: off-cycle churn with exact 0.0 exposure
    sd = t[(t["id"] == "same_day") & (t["event"] == 1)]
    assert len(sd) == 1 and float(sd["exposure"].iloc[0]) == 0.0
    assert bool(sd["is_off_cycle_event"].iloc[0]) is True

    # With renewal_tolerance=0.0, pre_tol and post_tol become off-cycle churns!
    t0 = expand_person_period(design, renewal_tolerance=0.0).table
    assert int(t0["event"].sum()) == 5
    assert bool(t0[(t0["id"] == "pre_tol") & (t0["event"] == 1)]["is_off_cycle_event"].iloc[0])
    assert bool(t0[(t0["id"] == "post_tol") & (t0["event"] == 1)]["is_off_cycle_event"].iloc[0])


def test_design_without_billing_cycle_expands_cleanly_and_validates_args():
    df = pd.DataFrame({"id": [1, 2], "o": ["2024-01-01", "2024-01-01"], "c": ["2024-01-15", None]})
    design = StudyDesign.from_event_dates(
        df, id_col="id", origin_col="o", churn_date_col="c", active_as_of="2024-01-22"
    )
    pp = expand_person_period(design, base_period="week")
    assert pp.billing_cycle_col is None
    assert (pp.table["is_renewal_period"] == 0).all()
    assert int(pp.table["event"].sum()) == 1
    assert _total_off_cycle_days(pp.table, 1) == pytest.approx(14.0)
    assert _total_off_cycle_days(pp.table, 2) == pytest.approx(21.0)

    with pytest.raises(TenureValidationError, match="Unsupported base_period"):
        expand_person_period(design, base_period="fortnight")
    with pytest.raises(TenureValidationError, match="renewal_tolerance"):
        expand_person_period(design, renewal_tolerance=-1.0)


# --- 4. Exact two-component likelihood oracles (DB-4) ------------------------------------------


@pytest.mark.parametrize("link", ["cloglog", "logit"])
def test_likelihood_is_exactly_invariant_to_splitting_off_cycle_exposure(link):
    # Splitting a censored non-renewal interval of exposure 1.0 into [0.2, 0.3, 0.5] must give
    # the EXACT same log-likelihood under both cloglog and logit (DB-4).
    eta_val = -2.3
    ll_whole = discrete_log_likelihood(
        events=np.array([0]),
        eta=np.array([eta_val]),
        exposure=np.array([1.0]),
        is_renewal=np.array([0]),
        link=link,
    )
    ll_split = discrete_log_likelihood(
        events=np.array([0, 0, 0]),
        eta=np.array([eta_val, eta_val, eta_val]),
        exposure=np.array([0.2, 0.3, 0.5]),
        is_renewal=np.array([0, 0, 0]),
        link=link,
    )
    assert ll_split == pytest.approx(ll_whole, rel=1e-13, abs=1e-13)


def test_row_hazard_and_log_likelihood_match_hand_formulas_and_stay_stable():
    # Hand-computed check across: renewal event, renewal survive, partial off-cycle event,
    # partial off-cycle survive, and same-day churn (exposure=0 -> 1-day floor).
    eta = np.array([-1.5, -1.5, -3.0, -3.0, -3.0])
    exp = np.array([1.0, 1.0, 0.4, 0.6, 0.0])
    ren = np.array([1, 1, 0, 0, 0])
    ev = np.array([1, 0, 1, 0, 1])
    floor = 1.0 / 30.0

    # --- cloglog hand oracle ---
    h_cll = row_hazard(eta[:4], exp[:4], ren[:4], link="cloglog")
    want_cll = np.array(
        [
            1.0 - np.exp(-np.exp(-1.5)),
            1.0 - np.exp(-np.exp(-1.5)),
            1.0 - np.exp(-0.4 * np.exp(-3.0)),
            1.0 - np.exp(-0.6 * np.exp(-3.0)),
        ]
    )
    np.testing.assert_allclose(h_cll, want_cll, rtol=1e-13)
    h4_cll = 1.0 - np.exp(-floor * np.exp(-3.0))
    want_ll_cll = (
        np.log(want_cll[0])
        + np.log(1.0 - want_cll[1])
        + np.log(want_cll[2])
        + np.log(1.0 - want_cll[3])
        + np.log(h4_cll)
    )
    got_ll_cll = discrete_log_likelihood(
        ev, eta, exp, ren, link="cloglog", zero_exposure_floor=floor
    )
    assert got_ll_cll == pytest.approx(want_ll_cll, rel=1e-12)

    # --- logit hand oracle ---
    h_log = row_hazard(eta[:4], exp[:4], ren[:4], link="logit")
    want_log = np.array(
        [
            1.0 / (1.0 + np.exp(1.5)),
            1.0 / (1.0 + np.exp(1.5)),
            1.0 - (1.0 + np.exp(-3.0)) ** (-0.4),
            1.0 - (1.0 + np.exp(-3.0)) ** (-0.6),
        ]
    )
    np.testing.assert_allclose(h_log, want_log, rtol=1e-13)
    h4_log = 1.0 - (1.0 + np.exp(-3.0)) ** (-floor)
    want_ll_log = (
        np.log(want_log[0])
        + np.log(1.0 - want_log[1])
        + np.log(want_log[2])
        + np.log(1.0 - want_log[3])
        + np.log(h4_log)
    )
    got_ll_log = discrete_log_likelihood(ev, eta, exp, ren, link="logit", zero_exposure_floor=floor)
    assert got_ll_log == pytest.approx(want_ll_log, rel=1e-12)

    # Numerical stability at extreme eta (-50, +50)
    for link in ("cloglog", "logit"):
        ll_ext = discrete_log_likelihood(
            np.array([1, 0, 1, 0]),
            np.array([-50.0, -50.0, 50.0, 50.0]),
            np.array([0.5, 0.5, 0.5, 0.5]),
            np.array([0, 0, 1, 1]),
            link=link,
        )
        assert np.isfinite(ll_ext)


def test_saturated_period_only_mle_on_aligned_full_periods_matches_delayed_entry_km():
    # Oracle from revised T-19/T-20 plan: a saturated period-only fit on aligned, full monthly
    # periods (with delayed entry!) matches delayed-entry Kaplan-Meier at every period boundary.
    base = pd.Timestamp("2024-01-01")
    # 12 customers with aligned monthly entries & exits (including delayed entry at period 1 & 2)
    specs = [
        # (entry_m, exit_m, event)
        (0, 1, 1),
        (0, 1, 1),
        (0, 2, 1),
        (0, 2, 0),
        (0, 3, 1),
        (0, 4, 0),
        (0, 4, 1),
        (1, 2, 1),  # delayed entrant at month 1
        (1, 3, 0),  # delayed entrant at month 1
        (1, 4, 1),  # delayed entrant at month 1
        (2, 3, 1),  # delayed entrant at month 2
        (2, 4, 0),  # delayed entrant at month 2
    ]
    rows = []
    for idx, (e_m, x_m, ev) in enumerate(specs):
        o = base
        entry_d = o + pd.DateOffset(months=e_m)
        exit_d = o + pd.DateOffset(months=x_m)
        rows.append(
            {
                "id": idx,
                "origin": o,
                "entry": entry_d,
                "exit": exit_d,
                "status": "churn" if ev else "active",
            }
        )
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
    pp = expand_person_period(design, base_period="month").table
    # All rows are aligned full periods (exposure == 1.0)
    assert np.allclose(pp["exposure"].to_numpy(), 1.0)

    periods = sorted(pp["period"].unique())
    p_idx = pp["period"].map({p: i for i, p in enumerate(periods)}).to_numpy()
    y = pp["event"].to_numpy(dtype=float)
    exp = pp["exposure"].to_numpy(dtype=float)
    ren = pp["is_renewal_period"].to_numpy(dtype=int)

    # Independent oracle: delayed-entry KaplanMeier evaluated at each calendar month tenure
    km = tenure.KaplanMeier().fit(design)
    km_times = [(base + pd.DateOffset(months=k) - base).days for k in periods]
    s_km = km.survival_at(km_times)["survival"].to_numpy(dtype=float)

    # Optimize the exact saturated period-only log-likelihood for both links via black-box BFGS
    # (central-difference gradient with eps=1e-5 achieves ~1e-10 gradient accuracy).
    eps = 1e-5
    for link in ("logit", "cloglog"):

        def _nll(beta: np.ndarray, _link: str = link) -> float:
            return -discrete_log_likelihood(y, beta[p_idx], exp, ren, link=_link)

        def _grad(beta: np.ndarray, _nll_fn=_nll) -> np.ndarray:
            g = np.empty_like(beta)
            for j in range(len(beta)):
                step = np.zeros_like(beta)
                step[j] = eps
                g[j] = (_nll_fn(beta + step) - _nll_fn(beta - step)) / (2.0 * eps)
            return g

        res = minimize(
            _nll,
            x0=np.zeros(len(periods)),
            jac=_grad,
            method="L-BFGS-B",
            options={"ftol": 1e-15, "gtol": 1e-8},
        )
        assert res.success, f"L-BFGS-B failed for {link}: {res.message}"
        h_hat = row_hazard(res.x, np.ones(len(periods)), np.zeros(len(periods)), link=link)
        s_discrete = np.cumprod(1.0 - h_hat)
        np.testing.assert_allclose(s_discrete, s_km, atol=1e-8)

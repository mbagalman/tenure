"""T-24 Vertical-Slice Beta (DB-7): one complete end-to-end billing-cycle workflow.

Exercises the full discrete-billing stack in a single coherent case:
- Mixed cadences: monthly (1m), quarterly (3m), semiannual (6m), annual (12m)
- Explicit calendar renewal anchors (``cycle_anchor_col``) for re-anchored / delayed accounts
- Off-cycle churn + mid-life cadence switches (``StudyDesign.from_intervals``)
- Bias audit (``TNR007`` warns when undeclared, passes when declared & aligned)
- Mid-cycle out-of-time split (``temporal_holdout`` at ``2024-07-15``)
- ``DiscreteHazard`` fitting, forward-clock ``churn_risk_scores``, out-of-time validation
  (``concordance``, ``brier``, ``integrated_brier``, ``calibration`` vs. stratified ``CoxPH``)
- Hand-checked upfront cohort LTV (``survival_weighted_ltv``) and mid-cycle ``residual_ltv``
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import tenure
from tenure import (
    CoxPH,
    DiscreteHazard,
    StudyDesign,
    brier,
    calibration,
    churn_risk_scores,
    concordance,
    integrated_brier,
    residual_ltv,
    summarize,
    survival_weighted_ltv,
    temporal_holdout,
)
from tenure.audit.report import Status
from tenure.outputs._common import PERIOD_DAYS


def _build_vertical_slice_panel(seed: int = 101) -> pd.DataFrame:
    """24-month mixed-cadence subscription panel (2023-01-01 to 2025-01-01) with explicit
    renewal anchors, all 4 cadences, off-cycle churn, and monthly->annual cadence switchers."""
    rng = np.random.default_rng(seed)
    h_off = 0.009
    h_ren = {"monthly": 0.055, "quarterly": 0.14, "semiannual": 0.22, "annual": 0.32}
    c_months = {"monthly": 1, "quarterly": 3, "semiannual": 6, "annual": 12}
    lam_off = -np.log(1.0 - h_off)
    lam_ren = {c: -np.log(1.0 - h) for c, h in h_ren.items()}

    start_cal = pd.Timestamp("2023-01-01")
    snap = pd.Timestamp("2025-01-01")
    rows = []
    cid = 0

    for cyc in ("monthly", "quarterly", "semiannual", "annual"):
        cm = c_months[cyc]
        for _ in range(320):
            cid += 1
            origin = start_cal + pd.DateOffset(months=int(rng.integers(0, 14)))
            # Re-anchor a subset of multi-month accounts so renewal phase != origin
            phase = int(rng.integers(0, cm)) if (cm > 1 and rng.random() < 0.5) else 0
            anchor = origin - pd.DateOffset(months=phase)
            plan = "pro" if rng.random() < 0.45 else "basic"
            mult = float(np.exp(-0.45 if plan == "pro" else 0.0))

            # 10% of monthly accounts switch to annual after 3 months (if still active)
            will_switch = cyc == "monthly" and rng.random() < 0.10
            switch_date = origin + pd.DateOffset(months=3) if will_switch else None

            cur_start = origin
            cur_cyc = cyc
            cur_cm = cm
            cur_anc = anchor
            m = 1

            while True:
                b_lo = origin + pd.DateOffset(months=m - 1)
                b_hi = origin + pd.DateOffset(months=m)
                if b_lo >= snap:
                    break
                eff_hi = min(b_hi, snap)
                frac = (eff_hi - b_lo).days / max((b_hi - b_lo).days, 1)

                # Off-cycle churn
                if rng.random() < -np.expm1(-lam_off * mult * frac):
                    d_off = max(round((eff_hi - b_lo).days * float(rng.uniform(0.25, 0.75))), 4)
                    churn_dt = min(b_lo + pd.to_timedelta(d_off, unit="D"), snap)
                    if churn_dt > cur_start:
                        rows.append(
                            {
                                "id": f"c{cid}",
                                "origin": origin,
                                "start": cur_start,
                                "end": churn_dt,
                                "event": 1,
                                "billing_cycle": cur_cyc,
                                "anchor": cur_anc,
                                "plan": plan,
                            }
                        )
                    cur_start = snap
                    break

                # Scheduled renewal at b_hi?
                mo_from_anc = (b_hi.year - cur_anc.year) * 12 + (b_hi.month - cur_anc.month)
                if b_hi <= snap and mo_from_anc > 0 and mo_from_anc % cur_cm == 0:
                    if rng.random() < -np.expm1(-lam_ren[cur_cyc] * mult):
                        rows.append(
                            {
                                "id": f"c{cid}",
                                "origin": origin,
                                "start": cur_start,
                                "end": b_hi,
                                "event": 1,
                                "billing_cycle": cur_cyc,
                                "anchor": cur_anc,
                                "plan": plan,
                            }
                        )
                        cur_start = snap
                        break

                # Cadence switch at switch_date (after surviving month 3 renewal)
                if switch_date is not None and b_hi == switch_date and b_hi < snap:
                    rows.append(
                        {
                            "id": f"c{cid}",
                            "origin": origin,
                            "start": cur_start,
                            "end": switch_date,
                            "event": 0,
                            "billing_cycle": cur_cyc,
                            "anchor": cur_anc,
                            "plan": plan,
                        }
                    )
                    cur_start = switch_date
                    cur_cyc = "annual"
                    cur_cm = 12
                    cur_anc = switch_date
                    switch_date = None

                m += 1

            if cur_start < snap:
                rows.append(
                    {
                        "id": f"c{cid}",
                        "origin": origin,
                        "start": cur_start,
                        "end": snap,
                        "event": 0,
                        "billing_cycle": cur_cyc,
                        "anchor": cur_anc,
                        "plan": plan,
                    }
                )

    return pd.DataFrame(rows)


def test_end_to_end_billing_vertical_slice():
    """Full vertical slice: ingestion -> audit (TNR007) -> mid-cycle temporal_holdout ->
    DiscreteHazard fit -> forward scoring -> out-of-time validation vs stratified Cox ->
    hand-checked cohort upfront LTV & mid-cycle residual LTV."""
    panel = _build_vertical_slice_panel(seed=101)

    # 1. Audit without billing_cycle_col catches unmodeled renewal clustering (TNR007 WARN)
    undeclared = StudyDesign.from_intervals(
        panel,
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["plan"],
    )
    rep_und = tenure.audit(undeclared, strictness="block")
    by_id_und = {r.check_id: r for r in [*rep_und.results, *rep_und.not_evaluated]}
    assert by_id_und["TNR007"].status is Status.WARN

    # 2. Declare billing_cycle_col + explicit cycle_anchor_col -> TNR007 PASS
    design = StudyDesign.from_intervals(
        panel,
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        billing_cycle_col="billing_cycle",
        cycle_anchor_col="anchor",
        covariate_cols=["plan", "billing_cycle"],
    )
    rep_dec = tenure.audit(design, strictness="block")
    by_id_dec = {r.check_id: r for r in [*rep_dec.results, *rep_dec.not_evaluated]}
    assert by_id_dec["TNR007"].status is Status.PASS
    assert by_id_dec["TNR007"].details["renewal_event_share"] > 0.5

    # 3. Mid-cycle temporal holdout (cutoff = 2024-07-15) + fit DiscreteHazard & stratified Cox
    cutoff = pd.Timestamp("2024-07-15")
    train, test = temporal_holdout(design, cutoff)

    disc = DiscreteHazard(
        link="cloglog", baseline="constant", penalizer=0.0, renewal_tolerance=2.0
    ).fit(train)
    assert disc.converged_

    # Static baseline on terminal training rows for cadence-stratified CoxPH comparison
    train_df = train.derive()
    term = train_df["exit_tenure"] == train_df.groupby("id")["exit_tenure"].transform("max")
    static_train_rows = train_df.loc[term].drop_duplicates(subset=["id"], keep="last")
    cox_train = StudyDesign.from_status(
        pd.DataFrame(
            {
                "id": static_train_rows["id"],
                "origin": static_train_rows["origin"],
                "entry": static_train_rows["origin"]
                + pd.to_timedelta(static_train_rows["entry_tenure"], unit="D"),
                "exit": static_train_rows["origin"]
                + pd.to_timedelta(static_train_rows["exit_tenure"], unit="D"),
                "status": np.where(static_train_rows["event"] == 1, "churn", "active"),
                "plan": static_train_rows["plan"],
                "billing_cycle": static_train_rows["billing_cycle"],
            }
        ),
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churn": "event", "active": "censored"},
        active_as_of=cutoff,
        entry_col="entry",
        billing_cycle_col="billing_cycle",
        covariate_cols=["plan", "billing_cycle"],
    )
    cox_strata = CoxPH(strata=["billing_cycle"]).fit(cox_train)

    # 4. Out-of-time validation on identical supported eval horizons
    eval_times = [30.0, 60.0, 90.0]
    ibs_disc = integrated_brier(disc, test, eval_times)
    ibs_cox = integrated_brier(cox_strata, test, eval_times)
    assert ibs_disc.estimate < ibs_cox.estimate

    b_disc = brier(disc, test, eval_times)
    assert (b_disc.table["brier"] < 0.25).all()
    c_disc = concordance(disc, test, horizon=90.0)
    assert c_disc.estimate > 0.55
    cal_disc = calibration(disc, test, horizon=90.0, n_bins=5)
    assert cal_disc.metadata["calibration_error"] < 0.08

    # 5. Forward-clock risk scoring on active test cohort
    # Two probe annual customers at 2024-07-15: one renewing Aug 1 (+17d), one Jan 1 (+170d)
    probe_df = pd.DataFrame(
        [
            ("near", "2023-08-01", "2023-08-01", pd.NaT, "annual", "basic"),
            ("mid", "2024-01-01", "2024-01-01", pd.NaT, "annual", "basic"),
        ],
        columns=["id", "origin", "anchor", "churn", "billing_cycle", "plan"],
    )
    probe_design = StudyDesign.from_event_dates(
        probe_df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=cutoff,
        billing_cycle_col="billing_cycle",
        cycle_anchor_col="anchor",
        covariate_cols=["plan", "billing_cycle"],
    )
    fwd_scores = churn_risk_scores(disc, probe_design, horizon=30.0, horizon_clock="forward")
    sc = fwd_scores.table.set_index("id")
    assert sc.loc["near", "risk_score"] > 5.0 * sc.loc["mid", "risk_score"]

    # 6. Hand-checked cohort upfront LTV across all 4 cadences
    cadences = ["monthly", "quarterly", "semiannual", "annual"]
    profiles = pd.DataFrame(
        {"plan": ["basic"] * 4, "billing_cycle": cadences},
        index=cadences,
    )
    sf = disc.predict_survival(profiles, origin="2024-01-01")
    d_m = 0.01
    m_len = PERIOD_DAYS["month"]
    # 2024 is a leap year: 1-year calendar horizon [2024-01-01, 2025-01-01) = 366 days
    ltv_up = survival_weighted_ltv(
        sf,
        period_margin={"monthly": 15.0, "quarterly": 14.0, "semiannual": 13.0, "annual": 12.0},
        horizon=366.0,
        discount_rate=d_m,
        period="month",
        min_at_risk=1,
        billing_timing="upfront",
    ).set_index("group")
    ltv_pro = survival_weighted_ltv(
        sf,
        period_margin={"monthly": 15.0, "quarterly": 14.0, "semiannual": 13.0, "annual": 12.0},
        horizon=366.0,
        discount_rate=d_m,
        period="month",
        min_at_risk=1,
        billing_timing="prorated",
    ).set_index("group")

    # Hand-verify annual (1 payment at t=0 = $144) and semiannual (Jan 1 & Jul 1)
    np.testing.assert_allclose(ltv_up.loc["annual", "ltv"], 144.0, rtol=1e-12)
    semi_curve = sf.curve("semiannual")
    t_jul1 = float((pd.Timestamp("2024-07-01") - pd.Timestamp("2024-01-01")).days)  # 182d
    s_jul1 = float(semi_curve.at(np.array([t_jul1]))[0][0])
    expected_semi = 78.0 * (1.0 + s_jul1 * (1.0 + d_m) ** (-t_jul1 / m_len))
    np.testing.assert_allclose(ltv_up.loc["semiannual", "ltv"], expected_semi, rtol=1e-10)
    # Multi-month upfront LTV strictly exceeds pro-rated (collects full cycle upfront before
    # off-cycle decay and intra-cycle discounting); monthly aligns closely on a 12-month step curve
    for c in ("quarterly", "semiannual", "annual"):
        assert ltv_up.loc[c, "ltv"] > ltv_pro.loc[c, "ltv"]
    assert abs(ltv_up.loc["monthly", "ltv"] - ltv_pro.loc["monthly", "ltv"]) < 1.0

    # summarize() also carries billing_timing="upfront" cleanly
    rep = summarize(
        sf,
        period_margin={"monthly": 15.0, "quarterly": 14.0, "semiannual": 13.0, "annual": 12.0},
        ltv_horizon=366.0,
        horizons=[90.0, 366.0],
        discount_rate=d_m,
        min_at_risk=1,
        audit_report=rep_dec,
        billing_timing="upfront",
    )
    assert rep.metadata["billing_timing"] == "upfront"
    assert "clean" in rep.metadata["audit_verdict"]

    # 7. Hand-checked mid-cycle residual_ltv(billing_timing="upfront") at cutoff 2024-07-15
    # Customer "mid" (annual, origin=anchor=2024-01-01, t0=196d at 2024-07-15):
    # Next renewal is 2025-01-01 (t=366d, u=170d from cutoff). Over a 200-day forward window:
    res_probe = residual_ltv(
        disc,
        probe_design,
        period_margin=12.0,
        horizon=200.0,
        discount_rate=d_m,
        period="month",
        min_at_risk=1,
        billing_timing="upfront",
    )
    mid_val = float(res_probe.table.set_index("id").loc["mid", "residual_ltv"])
    ann_curve = disc.predict_survival(
        {"plan": "basic"}, billing_cycle="annual", origin="2024-01-01"
    ).curve("plan=basic|billing_cycle=annual")
    t0_mid = float((cutoff - pd.Timestamp("2024-01-01")).days)  # 196d
    s_t0 = float(ann_curve.at(np.array([t0_mid]))[0][0])
    s_ren = float(ann_curve.at(np.array([366.0]))[0][0])
    u_mid = 366.0 - t0_mid  # 170d
    expected_mid_res = 144.0 * (s_ren / s_t0) * (1.0 + d_m) ** (-u_mid / m_len)
    np.testing.assert_allclose(mid_val, expected_mid_res, rtol=1e-10)

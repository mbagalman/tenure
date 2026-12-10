"""Run Tenure against three public external datasets in ``data/`` and check against oracles.

Datasets (place in ``data/``, gitignored):
- ``channing.csv``: R ``boot::channing`` (462 rows) -- textbook left truncation / delayed entry.
  Source: https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/boot/channing.csv
- ``heart.csv``: R ``survival::heart`` (172 rows / 103 patients) -- immortal time vs. TV-Cox.
  Source: https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/survival/heart.csv
- ``ravenstack_subscriptions.csv`` & ``ravenstack_accounts.csv``: dated SaaS subscriptions.
  Source: https://github.com/HariniMukesh/Behavioral_SaaS_Churn_analysis/tree/main/data/raw
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter

from tenure import (
    CoxPH,
    KaplanMeier,
    ParametricSurvival,
    StudyDesign,
    TenureValidationError,
    TimeVaryingCox,
    audit,
    calibration,
    churn_risk_scores,
    concordance,
    hybrid_survival,
    integrated_brier,
    landmark,
    logrank_test,
    residual_ltv,
    retention_at,
    summarize,
    survival_weighted_ltv,
    temporal_holdout,
)

DATA = Path(__file__).resolve().parent.parent / "data"


def hand_km(entry, exit_, event, t_query):
    """Independent textbook product-limit KM with delayed entry: risk set entry < u <= exit."""
    times = np.unique(exit_[event == 1])
    s = 1.0
    for u in times:
        if u > t_query:
            break
        n_risk = ((entry < u) & (exit_ >= u)).sum()
        d = ((exit_ == u) & (event == 1)).sum()
        if n_risk > 0:
            s *= 1.0 - d / n_risk
    return float(s)


def hand_breslow(entry, exit_, event, hazard, t_query):
    """Independent textbook entry-aware Breslow cumulative baseline hazard."""
    total = 0.0
    for u in np.unique(exit_[event == 1]):
        if u > t_query:
            break
        at_risk = (entry < u) & (exit_ >= u)
        d = ((exit_ == u) & (event == 1)).sum()
        total += d / hazard[at_risk].sum()
    return float(total)


def run_channing():
    path = DATA / "channing.csv"
    if not path.exists():
        print(f"Skipping Channing House: {path} not found.")
        return
    print("=" * 72)
    print("1. CHANNING HOUSE (R boot::channing -- textbook left truncation)")
    print("=" * 72)
    ch = pd.read_csv(path)
    print(
        f"Raw rows: {len(ch)}, events: {ch['cens'].sum()}, "
        f"entry>=exit rows: {(ch['entry'] >= ch['exit']).sum()}"
    )

    origin = pd.Timestamp("1900-01-01")
    month = 30.4375
    ch_dates = ch.copy()
    ch_dates["birth"] = origin
    ch_dates["entry_date"] = origin + pd.to_timedelta(ch_dates["entry"] * month, unit="D")
    ch_dates["exit_date"] = origin + pd.to_timedelta(ch_dates["exit"] * month, unit="D")
    ch_dates["status"] = np.where(ch_dates["cens"] == 1, "died", "censored")
    snap = ch_dates["exit_date"].max()

    try:
        StudyDesign.from_status(
            ch_dates,
            id_col="rownames",
            origin_col="birth",
            exit_col="exit_date",
            status_col="status",
            status_map={"died": "event", "censored": "censored"},
            active_as_of=snap,
            entry_col="entry_date",
            group_cols=["sex"],
            covariate_cols=["sex"],
            time_unit="month",
        )
    except TenureValidationError as err:
        print(f"Raw channing (entry==exit) cleanly rejected: {err}")

    clean = ch_dates[ch_dates["exit"] > ch_dates["entry"]].copy()
    delayed = StudyDesign.from_status(
        clean,
        id_col="rownames",
        origin_col="birth",
        exit_col="exit_date",
        status_col="status",
        status_map={"died": "event", "censored": "censored"},
        active_as_of=snap,
        entry_col="entry_date",
        group_cols=["sex"],
        covariate_cols=["sex"],
        time_unit="month",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audit(delayed)

    try:
        KaplanMeier().fit(delayed, by="sex")
    except TenureValidationError as err:
        print(f"\nFull-cohort KM by sex hit classic 1-person collapse at 781m:\n  {err}")

    # Standard Klein & Moeschberger (Sec. 4.6) conditioning: age >= 816 months (68 years)
    cond = clean[clean["exit"] > 816].copy()
    cond["entry_816"] = np.maximum(cond["entry"], 816)
    cond["entry_date_816"] = origin + pd.to_timedelta(cond["entry_816"] * month, unit="D")
    delayed_816 = StudyDesign.from_status(
        cond,
        id_col="rownames",
        origin_col="birth",
        exit_col="exit_date",
        status_col="status",
        status_map={"died": "event", "censored": "censored"},
        active_as_of=snap,
        entry_col="entry_date_816",
        group_cols=["sex"],
        covariate_cols=["sex"],
        time_unit="month",
    )
    km_del = KaplanMeier().fit(delayed_816, by="sex")
    tbl_816 = delayed_816.derive()
    max_km_err = 0.0
    print("\nKM verification vs hand-looped delayed-entry KM (age >= 816m):")
    for sex in ("Female", "Male"):
        sub = tbl_816[tbl_816["sex"] == sex]
        for age in (900.0, 960.0, 1020.0):
            got = float(km_del.survival_.survival_at([age], group=sex)["survival"].iloc[0])
            want = hand_km(
                sub["entry_tenure"].to_numpy(),
                sub["exit_tenure"].to_numpy(),
                sub["event"].to_numpy(),
                age,
            )
            err = abs(got - want)
            max_km_err = max(max_km_err, err)
            print(
                f"  {sex:6s} age={age:6.0f}m: Tenure={got:.6f}  hand_KM={want:.6f}  diff={err:.2e}"
            )
    print(f"Max KM error vs hand formula: {max_km_err:.2e}")

    tbl = delayed.derive()
    cox_del = CoxPH().fit(delayed)
    ll_frame = pd.DataFrame(
        {
            "sex_Male": (clean["sex"] == "Male").astype(float).to_numpy(),
            "entry": clean["entry"].to_numpy(float),
            "exit": clean["exit"].to_numpy(float),
            "event": clean["cens"].to_numpy(int),
        }
    )
    ll_cox = CoxPHFitter().fit(ll_frame, duration_col="exit", event_col="event", entry_col="entry")
    print(
        f"\nCoxPH sex_Male: Tenure={cox_del.fitter.params_['sex_Male']:.6f} "
        f"(HR={np.exp(cox_del.fitter.params_['sex_Male']):.6f})  "
        f"lifelines={ll_cox.params_['sex_Male']:.6f}"
    )

    prof = pd.DataFrame({"sex": ["Female", "Male"]}, index=["Female", "Male"])
    sf_cox = cox_del.predict_survival(prof)
    enc_all = cox_del.encode_for_prediction(delayed)
    haz = np.exp(cox_del.fitter.predict_log_partial_hazard(enc_all).to_numpy(float))
    max_cox_err = 0.0
    print("\nCoxPH survival (Tenure entry-aware vs hand Breslow vs raw lifelines):")
    for sex, x_val in (("Female", 0.0), ("Male", 1.0)):
        lph = float(
            cox_del.fitter.predict_log_partial_hazard(pd.DataFrame({"sex_Male": [x_val]})).iloc[0]
        )
        ll_sf = ll_cox.predict_survival_function(pd.DataFrame({"sex_Male": [x_val]}))
        for age in (960.0, 1020.0):
            got = float(sf_cox.survival_at([age], group=sex)["survival"].iloc[0])
            h0 = hand_breslow(
                tbl["entry_tenure"].to_numpy(),
                tbl["exit_tenure"].to_numpy(),
                tbl["event"].to_numpy(),
                haz,
                age,
            )
            want = float(np.exp(-h0 * np.exp(lph)))
            ll_idx = int(np.searchsorted(ll_sf.index.to_numpy(float), age, side="right")) - 1
            ll_got = float(ll_sf.iloc[ll_idx, 0])
            err = abs(got - want)
            max_cox_err = max(max_cox_err, err)
            print(
                f"  {sex:6s} age={age:6.0f}m: Tenure={got:.6f}  hand_Breslow={want:.6f} "
                f"(diff={err:.2e})  raw_lifelines={ll_got:.6f}"
            )
    print(f"Max Cox survival error vs hand Breslow: {max_cox_err:.2e}")
    print(f"Log-rank (delayed entry): {logrank_test(delayed, by='sex').summary}")


def run_stanford_heart():
    path = DATA / "heart.csv"
    if not path.exists():
        print(f"Skipping Stanford Heart: {path} not found.")
        return
    print("\n" + "=" * 72)
    print("2. STANFORD HEART TRANSPLANT (R survival::heart -- immortal time vs TV-Cox)")
    print("=" * 72)
    heart = pd.read_csv(path)
    origin = pd.Timestamp("1970-01-01")
    h = heart.copy()
    h["origin"] = origin
    h["start_date"] = origin + pd.to_timedelta(h["start"], unit="D")
    h["stop_date"] = origin + pd.to_timedelta(h["stop"], unit="D")
    h["age_x_tx"] = h["age"] * h["transplant"]

    static_rows = []
    for pid, g in h.groupby("id"):
        g = g.sort_values("start")
        static_rows.append(
            {
                "id": pid,
                "origin": origin,
                "exit_date": g["stop_date"].iloc[-1],
                "status": "died" if int(g["event"].max()) == 1 else "censored",
                "ever_transplant": "yes" if int(g["transplant"].max()) == 1 else "no",
                "age": float(g["age"].iloc[0]),
                "year": float(g["year"].iloc[0]),
                "surgery": int(g["surgery"].iloc[0]),
            }
        )
    static_df = pd.DataFrame(static_rows)
    static_design = StudyDesign.from_status(
        static_df,
        id_col="id",
        origin_col="origin",
        exit_col="exit_date",
        status_col="status",
        status_map={"died": "event", "censored": "censored"},
        active_as_of=static_df["exit_date"].max(),
        includes_pre_entry_churners=True,
        attest_origin_correct=True,
        group_cols=["ever_transplant"],
        covariate_cols=["ever_transplant", "age", "year", "surgery"],
    )
    naive_cox = CoxPH().fit(static_design)
    print(
        f"Naive static Cox (biased): ever_transplant "
        f"coef={naive_cox.fitter.params_['ever_transplant_yes']:.4f}, "
        f"HR={np.exp(naive_cox.fitter.params_['ever_transplant_yes']):.4f}"
    )

    iv_design = StudyDesign.from_intervals(
        h,
        id_col="id",
        origin_col="origin",
        interval_start_col="start_date",
        interval_end_col="stop_date",
        event_col="event",
        covariate_cols=["age", "year", "surgery", "transplant"],
    )
    tvc = TimeVaryingCox().fit(iv_design)
    print("\nTimeVaryingCox (age + year + surgery + transplant):")
    print(tvc.summary.to_string(index=False))

    iv_int = StudyDesign.from_intervals(
        h,
        id_col="id",
        origin_col="origin",
        interval_start_col="start_date",
        interval_end_col="stop_date",
        event_col="event",
        covariate_cols=["age", "transplant", "age_x_tx", "surgery", "year"],
    )
    tvc_int = TimeVaryingCox().fit(iv_int)
    ctv_ll = CoxTimeVaryingFitter().fit(
        h[["id", "start", "stop", "event", "age", "transplant", "age_x_tx", "surgery", "year"]],
        id_col="id",
        start_col="start",
        stop_col="stop",
        event_col="event",
    )
    diff = np.abs(tvc_int.fitter.params_.to_numpy() - ctv_ll.params_.to_numpy()).max()
    print(f"\nR vignette interaction model max coef diff vs lifelines: {diff:.2e}")

    lm30 = landmark(iv_design, landmark_time=30.0)
    cox_lm30 = CoxPH().fit(lm30)
    print(
        f"Landmark(30d) CoxPH: n={lm30.n}, "
        f"transplant HR={np.exp(cox_lm30.fitter.params_['transplant']):.4f}"
    )


def run_ravenstack():
    subs_path = DATA / "ravenstack_subscriptions.csv"
    accts_path = DATA / "ravenstack_accounts.csv"
    if not subs_path.exists() or not accts_path.exists():
        print(f"Skipping RavenStack: {subs_path} or {accts_path} not found.")
        return
    print("\n" + "=" * 72)
    print("3. RAVENSTACK SAAS SUBSCRIPTIONS (5,000 dated subscriptions, 500 accounts)")
    print("=" * 72)
    subs = pd.read_csv(subs_path)
    accts = pd.read_csv(accts_path)
    subs["start_date"] = pd.to_datetime(subs["start_date"])
    subs["end_date"] = pd.to_datetime(subs["end_date"])
    snap = max(subs["start_date"].max(), subs["end_date"].max())

    merged = subs.merge(
        accts[["account_id", "industry", "country", "referral_source"]],
        on="account_id",
        how="left",
    )
    design = StudyDesign.from_event_dates(
        merged,
        id_col="subscription_id",
        origin_col="start_date",
        churn_date_col="end_date",
        active_as_of=snap,
        analysis_start=merged["start_date"].min(),
        includes_pre_entry_churners=True,
        group_cols=["plan_tier", "billing_frequency"],
        covariate_cols=["plan_tier", "billing_frequency", "seats", "is_trial", "auto_renew_flag"],
    )
    report = audit(design)
    print("Audit:", repr(report))

    km = KaplanMeier().fit(design, by="plan_tier")
    paid_mrr = merged.loc[~merged["is_trial"]].groupby("plan_tier")["mrr_amount"].median().to_dict()
    summary = summarize(
        km,
        period_margin=paid_mrr,
        ltv_horizon=365.0,
        horizons=[90, 180, 365],
        period="month",
        discount_rate=0.01,
        audit_report=report,
    )
    print(summary.to_markdown())

    cox = CoxPH().fit(design)
    scores = churn_risk_scores(cox, horizon=180.0, audit_report=report)
    print("churn_risk_scores:", repr(scores))
    mrr_series = merged.set_index("subscription_id")["mrr_amount"].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rl = residual_ltv(
            cox,
            design,
            period_margin=mrr_series,
            horizon=180.0,
            discount_rate=0.01,
            period="month",
            audit_report=report,
        )
    print(f"residual_ltv: {rl!r}, total=${rl.metadata['total_residual_ltv']:,.2f}")

    pos_merged = merged[
        (merged["start_date"] < snap)
        & (merged["end_date"].isna() | (merged["end_date"] > merged["start_date"]))
    ].copy()
    pos_design = StudyDesign.from_event_dates(
        pos_merged,
        id_col="subscription_id",
        origin_col="start_date",
        churn_date_col="end_date",
        active_as_of=snap,
        analysis_start=pos_merged["start_date"].min(),
        includes_pre_entry_churners=True,
        group_cols=["plan_tier", "billing_frequency"],
        covariate_cols=["plan_tier", "billing_frequency", "seats", "is_trial", "auto_renew_flag"],
    )
    audit(pos_design)
    hyb = hybrid_survival(
        KaplanMeier().fit(pos_design), ParametricSurvival("weibull").fit(pos_design)
    )
    ltv_hyb = survival_weighted_ltv(
        hyb, period_margin=float(pos_merged["mrr_amount"].mean()), horizon=730.0
    )
    print("\n2-year Hybrid LTV:", ltv_hyb.round(2).to_dict("records"))

    cutoff = pd.Timestamp("2024-06-30")
    train, test = temporal_holdout(pos_design, cutoff=cutoff)
    cox_tr = CoxPH().fit(train)
    weib_tr = ParametricSurvival("weibull").fit(train)
    c_idx = concordance(cox_tr, test)
    ibs_cox = integrated_brier(cox_tr, test, times=[30.0, 60.0, 90.0, 120.0])
    ibs_weib = integrated_brier(weib_tr, test, times=[30.0, 60.0, 90.0, 120.0])
    cal_cox = calibration(cox_tr, test, horizon=90.0, n_bins=5)
    print(
        f"Out-of-time ({cutoff.date()}): C-index={c_idx.estimate:.4f}, "
        f"Cox IBS={ibs_cox.estimate:.4f}, Weibull IBS={ibs_weib.estimate:.4f}, "
        f"Calib@90d err={cal_cox.metadata['calibration_error']:.4f}"
    )

    cut_df = merged[~(merged["end_date"] < pd.Timestamp("2024-01-01"))].copy()
    cut_design = StudyDesign.from_event_dates(
        cut_df,
        id_col="subscription_id",
        origin_col="start_date",
        churn_date_col="end_date",
        active_as_of=snap,
    )
    tnr006 = next(r for r in audit(cut_design).results if r.check_id == "TNR006")
    print(
        f"Simulated window cut (2024-01-01) -> TNR006 {tnr006.status.value.upper()}: "
        f"first={tnr006.details['first_churn_date']}, expected={tnr006.details['expected']:.1f}"
    )

    print("KM retention_at(90d):", retention_at(km, [90]).round(4).to_dict("records"))


if __name__ == "__main__":
    run_channing()
    run_stanford_heart()
    run_ravenstack()

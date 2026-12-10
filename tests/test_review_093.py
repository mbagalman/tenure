"""Regression tests for the seven defects an external review found in v0.9.3.

1. CoxPH's Breslow baseline ignored delayed entry (lifelines counts not-yet-entered subjects at
   risk), overstating absolute survival. Oracle: a hand-looped Breslow over ``entry < t <= exit``.
2. TimeVaryingCox path predictions claimed support past the path's last stop.
3. Brier/calibration read a parametric curve's plotting grid instead of the fitted curve.
   Oracle: an exponential model is memoryless, so its conditional survival is S(t) for everyone.
4. Catching AuditBlockedError let the blocked design be fitted anyway.
5. A blank explicit entry date became NaN and passed TNR001.
6. A same-day churn (exit == entry == 0) aborted temporal_holdout.
7. from_status kept an exit after active_as_of as an observed churn.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter

import tenure
from tenure import (
    AuditBlockedError,
    CoxPH,
    KaplanMeier,
    ParametricSurvival,
    StudyDesign,
    TenureValidationError,
    TimeVaryingCox,
    retention_at,
    rmst,
    temporal_holdout,
)
from tenure.validation.metrics import _conditional_survival_matrix

BASE = pd.Timestamp("2024-01-01")


def _d(days: float) -> pd.Timestamp:
    return BASE + pd.to_timedelta(days, unit="D")


# --- 1: entry-aware Breslow baseline ------------------------------------------------------------


def _delayed_entry_design(strata_col: bool = False, seed: int = 0, n: int = 60):
    rng = np.random.default_rng(seed)
    entry = rng.choice([0, 0, 3, 6, 10], size=n)
    life = rng.exponential(12, size=n) + 0.5
    exit_ = np.round(entry + life)
    exit_ = np.maximum(exit_, entry + 1)
    status = np.where(rng.random(n) < 0.7, "churned", "lost")
    df = pd.DataFrame(
        {
            "id": range(n),
            "origin": BASE,
            "entry": [_d(e) for e in entry],
            "exit": [_d(e) for e in exit_],
            "status": status,
            "x": rng.integers(0, 2, size=n),
            "plan": rng.choice(["a", "b"], size=n),
        }
    )
    design = StudyDesign.from_status(
        df,
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churned": "event", "lost": "censored"},
        active_as_of=_d(500),
        entry_col="entry",
        covariate_cols=["x", "plan"] if strata_col else ["x"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tenure.audit(design, strictness="warn")
    return design


def _hand_breslow(entry, exit_, event, hazard, t):
    """Cumulative baseline hazard at t, one event time at a time (the textbook definition)."""
    total = 0.0
    for u in np.unique(exit_[event == 1]):
        if u > t:
            break
        at_risk = (entry < u) & (exit_ >= u)
        total += event[(exit_ == u)].sum() / hazard[at_risk].sum()
    return total


def test_cox_survival_uses_entry_aware_risk_set():
    design = _delayed_entry_design()
    model = CoxPH().fit(design)
    table = design.derive()
    f = model.fitter
    log_ph = f.predict_log_partial_hazard(table[["x"]]).to_numpy()
    hazard = np.exp(log_ph)
    entry = table["entry_tenure"].to_numpy(float)
    exit_ = table["exit_tenure"].to_numpy(float)
    event = table["event"].to_numpy(int)
    profile_lph = float(f.predict_log_partial_hazard(pd.DataFrame({"x": [0]})).iloc[0])

    curve = model.predict_survival(pd.DataFrame({"x": [0]}))
    for t in (4.0, 8.0, 15.0):
        expected = np.exp(-_hand_breslow(entry, exit_, event, hazard, t) * np.exp(profile_lph))
        got = float(curve.survival_at([t])["survival"].iloc[0])
        assert got == pytest.approx(expected, rel=1e-10)


def test_cox_baseline_unchanged_without_delayed_entry():
    rng = np.random.default_rng(4)
    n = 80
    df = pd.DataFrame(
        {
            "id": range(n),
            "origin": BASE,
            "exit": [_d(d) for d in np.round(rng.exponential(20, n)) + 1],
            "status": np.where(rng.random(n) < 0.7, "churned", "lost"),
            "x": rng.integers(0, 2, n),
        }
    )
    design = StudyDesign.from_status(
        df,
        id_col="id",
        origin_col="origin",
        exit_col="exit",
        status_col="status",
        status_map={"churned": "event", "lost": "censored"},
        active_as_of=_d(500),
        covariate_cols=["x"],
    )
    model = CoxPH().fit(design)
    t = design.derive()
    raw = CoxPHFitter().fit(
        pd.DataFrame({"x": t["x"], "T": t["exit_tenure"], "E": t["event"]}), "T", "E"
    )
    np.testing.assert_allclose(
        model.fitter.baseline_cumulative_hazard_.to_numpy(),
        raw.baseline_cumulative_hazard_.to_numpy(),
        rtol=1e-10,
    )


def test_stratified_cox_baseline_is_entry_aware_per_stratum():
    design = _delayed_entry_design(strata_col=True, seed=2, n=120)
    model = CoxPH(strata=["plan"]).fit(design)
    table = design.derive()
    f = model.fitter
    hazard = np.exp(f.predict_log_partial_hazard(table[["x"]]).to_numpy())
    for level in ("a", "b"):
        m = (table["plan"] == level).to_numpy()
        entry = table["entry_tenure"].to_numpy(float)[m]
        exit_ = table["exit_tenure"].to_numpy(float)[m]
        event = table["event"].to_numpy(int)[m]
        profile = pd.DataFrame({"x": [1], "plan": [level]})
        lph = float(f.predict_log_partial_hazard(pd.DataFrame({"x": [1]})).iloc[0])
        curve = model.predict_survival(profile)
        t = 9.0
        expected = np.exp(-_hand_breslow(entry, exit_, event, hazard[m], t) * np.exp(lph))
        got = float(curve.survival_at([t])["survival"].iloc[0])
        assert got == pytest.approx(expected, rel=1e-10)


# --- 2: time-varying Cox path support ----------------------------------------------------------


def test_tvcox_path_support_ends_at_last_stop():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        flip, end = int(rng.integers(5, 30)), int(rng.integers(10, 60))
        ev = int(rng.random() < 0.7)
        if flip < end:
            rows += [
                {"id": i, "origin": BASE, "start": _d(0), "end": _d(flip), "event": 0, "x": 0},
                {"id": i, "origin": BASE, "start": _d(flip), "end": _d(end), "event": ev, "x": 1},
            ]
        else:
            rows.append(
                {"id": i, "origin": BASE, "start": _d(0), "end": _d(end), "event": ev, "x": 0}
            )
    kw = dict(
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["x"],
    )
    model = TimeVaryingCox().fit(StudyDesign.from_intervals(pd.DataFrame(rows), **kw))
    path = StudyDesign.from_intervals(
        pd.DataFrame(
            [{"id": 0, "origin": BASE, "start": _d(0), "end": _d(10), "event": 0, "x": 0}]
        ),
        **kw,
    )
    sf = model.predict_survival(path)
    ret = retention_at(sf, horizons=[5, 40])
    assert ret["supported"].tolist() == [True, False]
    out = rmst(sf, horizon=40).iloc[0]
    assert out["effective_horizon"] == pytest.approx(10.0)
    assert bool(out["truncated"]) is True


# --- 3: validation evaluates the fitted curve, not its plotting grid ---------------------------


def test_brier_conditions_on_fitted_parametric_curve():
    rng = np.random.default_rng(3)
    n = 600
    origin = [_d(int(k)) for k in rng.integers(0, 200, n)]
    life = rng.exponential(120, n)
    churn = [o + pd.to_timedelta(float(v), unit="D") for o, v in zip(origin, life, strict=True)]
    snap = _d(400)
    df = pd.DataFrame({"id": range(n), "o": origin, "c": [c if c <= snap else None for c in churn]})
    design = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="o",
        churn_date_col="c",
        active_as_of=snap,
        includes_pre_entry_churners=True,
        attest_origin_correct=True,
    )
    tenure.audit(design, strictness="warn")
    train, test = temporal_holdout(design, cutoff=_d(250))
    model = ParametricSurvival("exponential").fit(train)
    times = np.array([30.0, 60.0, 300.0])
    est, n_extrapolated = _conditional_survival_matrix(model, test, times)
    # Memoryless: conditional survival t past ANY start equals S(t) from zero.
    curve = model.survival_.curve(model.survival_.groups[0])
    expected = curve.at(times)[0]
    np.testing.assert_allclose(est, np.tile(expected, (test.n, 1)), rtol=1e-9)
    assert n_extrapolated == 0  # a parametric model is defined everywhere


def test_km_brier_unchanged_by_curve_evaluation():
    """KM's at() IS the step lookup over its jump points, so KM predictions are unaffected."""
    demo = tenure.load_svod_demo(seed=0)
    design = StudyDesign.from_event_dates(
        demo,
        id_col="customer_id",
        origin_col="signup_date",
        churn_date_col="churn_date",
        active_as_of=demo["churn_date"].max(),
        includes_pre_entry_churners=True,
        attest_origin_correct=True,
    )
    tenure.audit(design, strictness="warn")
    cutoff = (
        design.canonical["origin"].min()
        + (design.canonical["origin"].max() - design.canonical["origin"].min()) * 0.7
    )
    train, test = temporal_holdout(design, cutoff=cutoff)
    km = KaplanMeier().fit(train)
    curve = km.survival_.curve(km.survival_.groups[0])
    est, _ = _conditional_survival_matrix(km, test, np.array([30.0]))
    starts = test.table["eval_start"].to_numpy(float)
    idx = lambda q: np.clip(np.searchsorted(curve.times, q, side="right") - 1, 0, None)  # noqa: E731
    expected = curve.survival[idx(starts + 30.0)] / curve.survival[idx(starts)]
    np.testing.assert_allclose(est[:, 0], np.clip(expected, 0, 1), rtol=1e-12)


# --- 4: a strict block persists through a caught AuditBlockedError ----------------------------


def _blocked_design():
    df = pd.DataFrame(
        {
            "id": range(20),
            "o": [_d(i) for i in range(20)],
            "c": [_d(i + 30) if i % 2 else None for i in range(20)],
        }
    )
    return StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="o",
        churn_date_col="c",
        active_as_of=_d(100),
        analysis_start=_d(10),
        includes_pre_entry_churners=False,
    )


def test_caught_block_still_refuses_fit():
    design = _blocked_design()
    with pytest.raises(AuditBlockedError):
        tenure.audit(design)
    assert design.audit_blocked == ["TNR001"]
    with pytest.raises(TenureValidationError, match="blocked by its audit"):
        KaplanMeier().fit(design)
    with pytest.raises(TenureValidationError, match="blocked by its audit"):
        temporal_holdout(design, cutoff=_d(50))


def test_warn_reaudit_is_the_explicit_override():
    design = _blocked_design()
    with pytest.raises(AuditBlockedError):
        tenure.audit(design)
    report = tenure.audit(design, strictness="warn")
    assert "TNR001" in {r.check_id for r in report.results if r.status.name == "WARN"}
    assert design.audit_blocked == []
    KaplanMeier().fit(design)  # now allowed


# --- 5: blank explicit entry dates are rejected ------------------------------------------------


def test_missing_entry_date_raises():
    df = pd.DataFrame(
        {
            "id": range(4),
            "o": [_d(0)] * 4,
            "e": [_d(5), None, _d(5), _d(5)],
            "c": [_d(10), _d(12), None, _d(20)],
        }
    )
    with pytest.raises(TenureValidationError, match="missing 'e' date"):
        StudyDesign.from_event_dates(
            df, id_col="id", origin_col="o", churn_date_col="c", active_as_of=_d(40), entry_col="e"
        )


# --- 6: same-day churn survives the temporal holdout -------------------------------------------


def test_same_day_churn_survives_temporal_holdout():
    df = pd.DataFrame(
        {
            "id": range(6),
            "o": [_d(i) for i in range(6)],
            "c": [_d(0), _d(10), None, _d(20), None, _d(40)],
        }
    )
    design = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="o",
        churn_date_col="c",
        active_as_of=_d(60),
        includes_pre_entry_churners=True,
        attest_origin_correct=True,
    )
    tenure.audit(design, strictness="warn")
    train, test = temporal_holdout(design, cutoff=_d(15))
    t = train.derive().set_index("id")
    assert t.loc[0, "exit_tenure"] == 0.0 and t.loc[0, "event"] == 1  # same-day churn kept
    assert t.loc[3, "event"] == 0  # churned after the cutoff -> censored in training
    assert t.loc[3, "exit_tenure"] == pytest.approx(12.0)
    assert train.interval is False
    KaplanMeier().fit(train)
    assert set(test.ids) == {2, 3, 4, 5}


# --- 7: from_status censors post-snapshot exits at the snapshot --------------------------------


def test_from_status_censors_exit_after_snapshot():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "o": [_d(0)] * 2,
            "x": [_d(25), _d(10)],
            "s": ["churned", "churned"],
        }
    )
    design = StudyDesign.from_status(
        df,
        id_col="id",
        origin_col="o",
        exit_col="x",
        status_col="s",
        status_map={"churned": "event"},
        active_as_of=_d(24),
    )
    t = design.derive().set_index("id")
    assert t.loc[1, "exit_tenure"] == 24.0 and t.loc[1, "event"] == 0
    assert t.loc[1, "status"] == "active"
    assert t.loc[2, "exit_tenure"] == 10.0 and t.loc[2, "event"] == 1
    assert t.loc[2, "status"] == "churned"


def test_cox_handles_same_day_churn_without_delayed_entry():
    """Same-day churn (exit == 0) fits in CoxPH when delayed entry is not modeled, matching
    lifelines on coefficients, baseline at t=0, survival, scoring, PH test, and holdout."""
    from tenure.estimators.cox import _breslow_increments

    rng = np.random.default_rng(7)
    n = 100
    dur = np.where(np.arange(n) < 12, 0, rng.integers(1, 60, n))
    ev = np.where(np.arange(n) < 12, 1, (rng.random(n) < 0.7).astype(int))
    df = pd.DataFrame(
        {
            "id": range(n),
            "origin": BASE,
            "churn": [_d(int(d)) if e else None for d, e in zip(dur, ev, strict=True)],
            "x": rng.integers(0, 2, n),
        }
    )
    design = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="origin",
        churn_date_col="churn",
        active_as_of=_d(100),
        includes_pre_entry_churners=True,
        attest_origin_correct=True,
        covariate_cols=["x"],
    )
    tenure.audit(design, strictness="warn")
    model = CoxPH().fit(design)

    t = design.derive()
    raw = CoxPHFitter().fit(
        pd.DataFrame({"x": t["x"], "T": t["exit_tenure"], "E": t["event"]}), "T", "E"
    )
    np.testing.assert_allclose(model.fitter.params_.to_numpy(), raw.params_.to_numpy(), rtol=1e-10)
    np.testing.assert_allclose(
        model.fitter.baseline_cumulative_hazard_.to_numpy(),
        raw.baseline_cumulative_hazard_.to_numpy(),
        rtol=1e-10,
    )
    assert float(model.fitter.baseline_cumulative_hazard_.loc[0.0].iloc[0]) > 0.0

    # _breslow_increments directly also counts entry == 0 subjects as at risk at t == 0.
    hazard = np.exp(raw.predict_log_partial_hazard(t[["x"]]).to_numpy(float))
    inc = _breslow_increments(
        raw.baseline_hazard_.index.to_numpy(float),
        t["entry_tenure"].to_numpy(float),
        t["exit_tenure"].to_numpy(float),
        t["event"].to_numpy(int),
        hazard,
    )
    np.testing.assert_allclose(inc, raw.baseline_hazard_.iloc[:, 0].to_numpy(float), rtol=1e-10)

    # Downstream scoring, PH diagnostics, and temporal_holdout all work cleanly.
    scores = tenure.churn_risk_scores(model, horizon=10.0)
    assert len(scores.table) == n
    assert model.proportional_hazards_test(warn=False).table.shape[0] == 1

    train, _test = temporal_holdout(design, cutoff=_d(30))
    CoxPH().fit(train)


def test_correct_baseline_preserves_lifelines_column_labels():
    design = _delayed_entry_design()
    model = CoxPH().fit(design)
    assert list(model.fitter.baseline_hazard_.columns) == ["baseline hazard"]
    assert list(model.fitter.baseline_cumulative_hazard_.columns) == ["baseline cumulative hazard"]
    assert list(model.fitter.baseline_survival_.columns) == ["baseline survival"]

    strat_design = _delayed_entry_design(strata_col=True, seed=2, n=120)
    strat = CoxPH(strata=["plan"]).fit(strat_design)
    assert list(strat.fitter.baseline_hazard_.columns) == ["a", "b"]
    assert list(strat.fitter.baseline_cumulative_hazard_.columns) == ["a", "b"]
    assert list(strat.fitter.baseline_survival_.columns) == ["a", "b"]

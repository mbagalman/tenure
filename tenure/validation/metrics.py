"""Validation metrics: concordance (C-index) and the time-dependent Brier score / IBS.

``concordance`` wraps lifelines' ``concordance_index`` (wrap-don't-reimplement) and evaluates a
model's per-subject risk against a ``TestCohort``'s post-cutoff outcomes (the eval clock). The
per-subject risk is obtained through a single dispatch (``_subject_risk``) so the metric stays
model-agnostic:

- Cox-family (CoxPH / TimeVaryingCox): the partial hazard ``exp(beta^T x)`` on each subject's
  covariates AS OF the cutoff -- a horizon-free, proportional-hazards risk score.
- A ``SurvivalFunction`` / KaplanMeier: ``1 - S(horizon)``. Overall KM is constant across subjects,
  so its C-index is ~0.5 by construction (it predicts a cohort curve, not individual risk).
- A raw per-subject risk array (advanced / testing).

WHY the Brier score / IBS below are hand-rolled rather than wrapped from ``scikit-survival`` (the
usual reference for IPCW Brier/IBS): we keep Tenure's core dependency-light (numpy + lifelines) with
no compiled/solver extras. scikit-survival pulls a heavier stack including compiled solver
dependencies (e.g. ``ecos``/``osqp``); on this project's environment (Python 3.14) that install
failed building ``ecos`` from source, which also meant we could not run it locally as a test oracle.
Wheel availability for new Python versions changes over time, so this is a "stay light / don't
require compiled extras" choice, not a permanent installability claim. The IPCW Brier score and IBS
are implemented directly here and validated against hand-computed references and known properties
(no-censoring reduces to the plain Brier; a perfect model scores 0; a constant 0.5 predictor scores
0.25). If a scikit-survival cross-check is wanted, it can be run out-of-band in an environment where
it installs.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from tenure._frame import ID, ORIGIN, unit_factor
from tenure.estimators.cox import predict_survival_aligned
from tenure.estimators.discrete_hazard import DiscreteHazard
from tenure.estimators.survival import SurvivalFunction
from tenure.exceptions import TenureValidationError
from tenure.outputs._common import as_survival
from tenure.validation.cv import _entry_aware_concordance, _strata_labels
from tenure.validation.result import VAL002_HORIZON_SUPPORT, ValidationResult


def _discrete_conditional_survival_matrix(
    model: DiscreteHazard,
    test_cohort,
    times: np.ndarray,
    *,
    future_schedule: Any = None,
) -> tuple[np.ndarray, int]:
    """Per-subject conditional survival on the eval clock for a fitted ``DiscreteHazard``.

    Uses ONLY prediction-time information from ``test_cohort.table`` (as-of-cutoff covariates,
    billing cycle, and original renewal anchor), holding cadence constant going forward unless
    an explicit ``future_schedule`` is supplied. Never reads realized post-cutoff switches from
    ``test_cohort.paths``.
    """
    model._require_fitted()
    if model.design.time_unit != test_cohort.time_unit:
        raise TenureValidationError(
            f"time_unit mismatch: model was fitted in {model.design.time_unit!r} but test_cohort "
            f"uses {test_cohort.time_unit!r}."
        )
    table = test_cohort.table
    starts = table["eval_start"].to_numpy(dtype=float)
    factor = unit_factor(test_cohort.time_unit)

    # Recover time-invariant origin per subject (exact from paths if present, else cutoff - start).
    prof = table.copy()
    paths = getattr(test_cohort, "paths", None)
    if (
        isinstance(paths, pd.DataFrame)
        and not paths.empty
        and ID in paths.columns
        and ORIGIN in paths.columns
    ):
        orig_map = paths.drop_duplicates(subset=[ID], keep="first").set_index(ID)[ORIGIN]
        origins = prof[ID].map(orig_map)
        if origins.isna().any():
            fallback = (
                test_cohort.prediction_time - pd.to_timedelta(starts * factor, unit="D")
            ).round("ms")
            origins = origins.fillna(pd.Series(fallback, index=prof.index))
        prof[ORIGIN] = pd.to_datetime(origins)
    else:
        prof[ORIGIN] = (
            test_cohort.prediction_time - pd.to_timedelta(starts * factor, unit="D")
        ).round("ms")

    labels = [f"__val_{i}" for i in range(len(prof))]
    prof.index = pd.Index(labels)
    sf = model.predict_survival(prof, future_schedule=future_schedule)

    n, m = len(prof), len(times)
    est = np.empty((n, m), dtype=float)
    n_extrapolated = 0
    for i, label in enumerate(labels):
        curve = sf.curve(label)
        s_start = float(curve.at(np.array([starts[i]]))[0][0])
        q = starts[i] + times
        s_q = np.asarray(curve.at(q)[0], dtype=float)
        est[i, :] = np.clip(s_q / s_start, 0.0, 1.0) if s_start > 0.0 else 0.0
        support = curve.effective_horizon(np.inf, 1)
        n_extrapolated += int((q > support + 1e-9).sum())
    return est, n_extrapolated


def _subject_risk(model, test_cohort, horizon, *, future_schedule: Any = None) -> np.ndarray:
    """Per-subject risk (higher => churns sooner), dispatched by model type (A3)."""
    if isinstance(model, np.ndarray | list | pd.Series):
        if future_schedule is not None:
            raise TenureValidationError("future_schedule is only supported for DiscreteHazard.")
        return np.asarray(model, dtype=float)

    if isinstance(model, DiscreteHazard):
        if horizon is None:
            raise TenureValidationError(
                "concordance on DiscreteHazard needs horizon=... on the post-cutoff eval clock "
                "(risk = 1 - S(eval_start + horizon) / S(eval_start)), because renewal timing "
                "makes churn risk horizon-dependent across billing cycles."
            )
        h = float(horizon)
        if not np.isfinite(h) or h <= 0.0:
            raise TenureValidationError(
                f"concordance horizon must be finite and > 0; got {horizon!r}."
            )
        est, _ = _discrete_conditional_survival_matrix(
            model, test_cohort, np.array([h]), future_schedule=future_schedule
        )
        return 1.0 - est[:, 0]

    if future_schedule is not None:
        raise TenureValidationError("future_schedule is only supported for DiscreteHazard.")

    fitter = getattr(model, "fitter", None)
    design = getattr(model, "design", None)
    if fitter is not None and getattr(design, "covariate_cols", None):
        # Cox-family: partial hazard on covariates as of the cutoff (horizon-free under PH).
        encoded = design.encode_covariates(test_cohort.table).reindex(
            columns=fitter.params_.index, fill_value=0.0
        )
        return fitter.predict_partial_hazard(encoded).to_numpy(dtype=float)

    survival = as_survival(model)
    if horizon is None:
        raise TenureValidationError(
            "concordance on a survival-function / KaplanMeier model needs horizon=... "
            "(risk = 1 - S(horizon))."
        )
    groups = survival.groups
    if len(groups) == 1:
        s = float(survival.survival_at([float(horizon)], group=groups[0])["survival"].iloc[0])
        return np.full(test_cohort.n, 1.0 - s)
    raise TenureValidationError(
        "C-index for a grouped survival function needs a per-subject group mapping (not yet "
        "supported); use a Cox or DiscreteHazard model for covariate-specific risk."
    )


def concordance(
    model,
    test_cohort,
    *,
    horizon: float | None = None,
    future_schedule: Any = None,
) -> ValidationResult:
    """Harrell's concordance index (C-index) of ``model`` on a held-out ``TestCohort`` (DV4-6).

    ``model`` is a fitted Cox-family estimator, a ``DiscreteHazard`` (requires ``horizon=...`` on
    the post-cutoff eval clock because renewal timing makes risk horizon-dependent), a
    ``SurvivalFunction`` / KaplanMeier (with a ``horizon``), or a raw per-subject risk array.
    Higher risk should mean shorter survival; the metric is computed on the cohort's eval clock
    (``eval_duration`` / ``eval_event``). 0.5 is random, 1.0 is perfect concordance. Returns a
    ``ValidationResult``.

    A STRATIFIED Cox is scored with within-stratum pairs (the stratified C-index, pooled by pair
    count): its partial hazard carries no baseline, so ranking it across strata would assume the
    shared baseline the model explicitly rejects. ``DiscreteHazard`` produces calibrated absolute
    conditional survival across cadences and renewal phases, so it is scored across all pairs.
    """
    risk = _subject_risk(model, test_cohort, horizon, future_schedule=future_schedule)
    table = test_cohort.table
    durations = table["eval_duration"].to_numpy(dtype=float)
    events = table["eval_event"].to_numpy(dtype=int)
    if len(risk) != len(durations):
        raise TenureValidationError(
            f"risk length ({len(risk)}) != test cohort size ({len(durations)})."
        )
    if not np.isfinite(risk).all():
        raise TenureValidationError(
            "risk scores must be finite (got NaN/inf); a covariate value as of the cutoff may be "
            "missing, or the model failed to converge."
        )

    strata = list(getattr(model, "strata", None) or [])
    try:
        if strata:
            # Within-stratum pairs on the eval clock (entry = 0, so per-stratum behavior is
            # exactly lifelines'); pooled by pair count -- the stratified C-index (review fix).
            estimate, _ = _entry_aware_concordance(
                np.zeros(len(durations)),
                durations,
                events,
                risk,
                groups=_strata_labels(table, strata),
            )
        else:
            # lifelines scores concordance as higher-predicted => longer survival, so feed -risk.
            estimate = float(concordance_index(durations, -risk, events))
    except (ZeroDivisionError, TenureValidationError) as exc:
        raise TenureValidationError(
            "C-index is undefined: the test cohort has no admissible (comparable) event pairs -- "
            "e.g. it is all-censored after the cutoff (or, for a stratified model, no stratum has "
            "a comparable pair). Choose an earlier cutoff or a cohort with post-cutoff churn."
        ) from exc

    train_design = getattr(model, "design", None)
    n_train_rows = int(train_design.n) if train_design is not None else None
    n_train_subjects = (
        int(train_design.canonical[ID].nunique()) if train_design is not None else None
    )
    metadata = {
        "metric": "c_index",
        "estimate": estimate,
        "horizon": horizon,
        "prediction_time": test_cohort.prediction_time,
        # Harrell's C handles right-censoring via admissible (comparable) pairs -- not ignored.
        "censoring_method": "right_censored_harrell",
        "pair_restriction": "within_stratum" if strata else "all",
        "model_type": type(model).__name__,
        "n_train_rows": n_train_rows,  # canonical rows (intervals for time-varying designs)
        "n_train_subjects": n_train_subjects,  # distinct customers
        "n_test": int(test_cohort.n),
        "warnings": [],
    }
    result_table = pd.DataFrame(
        [{"metric": "c_index", "estimate": estimate, "n_test": int(test_cohort.n)}]
    )
    return ValidationResult(table=result_table, metadata=metadata)


# --- Time-dependent Brier score + IBS (IPCW, hand-rolled -- see the module docstring for why) ---
#
# The IPCW Brier score (Graf et al. 1999) weights each test subject by the inverse probability of
# remaining uncensored, using a Kaplan-Meier estimate of the CENSORING distribution G. With no
# censoring G == 1 and it reduces to the plain Brier score. Predictions are CONDITIONAL survival on
# the eval clock (survival from each subject's tenure at the cutoff), so KM/Cox curves on the tenure
# clock are conditioned per subject before scoring.


def _step(col: np.ndarray, tindex: np.ndarray, q: float) -> float:
    """Right-continuous step lookup of a survival column at query time ``q`` (S=1 before t0)."""
    idx = int(np.searchsorted(tindex, q, side="right")) - 1
    return float(col[idx]) if idx >= 0 else 1.0


def _condition_columns(S, tindex, starts, times) -> tuple[np.ndarray, int]:
    """Per-subject conditional survival S(start_i + t)/S(start_i) on the eval clock.

    Also returns ``n_extrapolated`` = the number of (subject, time) cells whose query
    ``start_i + t`` exceeded the fitted curve's last time, where the step lookup holds the last
    survival value flat (extrapolation). The caller turns this into a fraction for VAL002.
    """
    n, m = S.shape[1], len(times)
    max_support = float(tindex[-1]) if len(tindex) else 0.0
    est = np.empty((n, m))
    n_extrapolated = 0
    for i in range(n):
        col = S[:, i]
        s_start = _step(col, tindex, starts[i])
        for j in range(m):
            q = starts[i] + times[j]
            if q > max_support:
                n_extrapolated += 1
            est[i, j] = (_step(col, tindex, q) / s_start) if s_start > 0 else 0.0
    return np.clip(est, 0.0, 1.0), n_extrapolated


def _condition_curve(curve, starts, times) -> tuple[np.ndarray, int]:
    """Per-subject conditional survival from ONE cohort curve, via the curve's own ``at``.

    Evaluates the curve itself rather than its stored ``times``/``survival`` arrays: for a
    parametric or hybrid curve those arrays are only a plotting grid over the observed range, and
    reading them as a step function would discard the fitted tail. Extrapolated cells are those
    past the curve's own supported horizon (its ``effective_horizon`` rule with no at-risk floor):
    the last event for KM, unlimited for a parametric model, the tail's reach for a hybrid.
    """
    starts = np.asarray(starts, dtype=float)
    times = np.asarray(times, dtype=float)
    query = starts[:, None] + times[None, :]
    s_start = np.asarray(curve.at(starts)[0], dtype=float)
    s_query = np.asarray(curve.at(query.ravel())[0], dtype=float).reshape(query.shape)
    safe = np.where(s_start > 0, s_start, 1.0)[:, None]
    est = np.where(s_start[:, None] > 0, s_query / safe, 0.0)
    support = curve.effective_horizon(np.inf, 1)
    n_extrapolated = int((query > support).sum())
    return np.clip(est, 0.0, 1.0), n_extrapolated


def _conditional_survival_matrix(
    model, test_cohort, times, *, future_schedule: Any = None
) -> tuple[np.ndarray, int]:
    """(n_test, n_times) predicted survival on the eval clock, dispatched by model type (A3)."""
    if isinstance(model, DiscreteHazard):
        return _discrete_conditional_survival_matrix(
            model, test_cohort, times, future_schedule=future_schedule
        )
    if future_schedule is not None:
        raise TenureValidationError("future_schedule is only supported for DiscreteHazard.")

    starts = test_cohort.table["eval_start"].to_numpy(dtype=float)
    fitter = getattr(model, "fitter", None)
    design = getattr(model, "design", None)
    if (
        fitter is not None
        and hasattr(fitter, "predict_survival_function")
        and getattr(design, "covariate_cols", None)
    ):
        # Cox PH: per-subject survival on the tenure clock, then conditioned at the cutoff.
        encoded = design.encode_covariates(test_cohort.table).reindex(
            columns=fitter.params_.index, fill_value=0.0
        )
        # A stratified model picks each subject's baseline hazard from the raw stratum label.
        for col in getattr(model, "strata", None) or []:
            encoded[col] = test_cohort.table[col].astype(str).to_numpy()
        surv = predict_survival_aligned(fitter, encoded)
        return _condition_columns(surv.to_numpy(), surv.index.to_numpy(dtype=float), starts, times)

    survival = model if isinstance(model, SurvivalFunction) else getattr(model, "survival_", None)
    if isinstance(survival, SurvivalFunction):
        if len(survival.groups) != 1:
            raise TenureValidationError(
                "Brier/IBS for a grouped survival function needs a per-subject group mapping; "
                "not yet supported."
            )
        return _condition_curve(survival.curve(survival.groups[0]), starts, times)

    raise TenureValidationError(
        f"Brier/IBS support CoxPH, DiscreteHazard, and overall survival functions; got "
        f"{type(model).__name__}. Time-varying / grouped Brier needs the full pre-cutoff "
        "covariate path and is not yet supported."
    )


# Out-of-time validation of a tenure-clock model ALWAYS extrapolates a little (the oldest active
# subject sits near the model's max tenure at the cutoff), so warning on any extrapolation cries
# wolf. We always record n_extrapolated / pct_extrapolated in metadata, but only WARN when a
# material fraction of scored cells extrapolate.
_EXTRAPOLATION_WARN_FRACTION = 0.20


def _model_support_warning(pct: float) -> str:
    return (
        f"{VAL002_HORIZON_SUPPORT}: {pct:.0%} of scored cells fall beyond the fitted model's "
        "tenure support (eval_start + time); survival is held flat there, so the score is partly "
        "extrapolated. Use an earlier prediction time, shorter eval times, or more training data."
    )


def _validate_times(times) -> np.ndarray:
    """Reject time grids that would silently corrupt the score: non-finite, non-positive, or not
    strictly increasing (which also rejects duplicates and unsorted grids -- the trapezoid IBS and
    the per-time scores assume a clean, ordered eval-clock grid)."""
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if not np.isfinite(times).all():
        raise TenureValidationError("Brier times must be finite.")
    if (times <= 0.0).any():
        raise TenureValidationError(
            "Brier times must be > 0 (they are post-cutoff eval-clock durations)."
        )
    if times.size > 1 and not np.all(np.diff(times) > 0):
        raise TenureValidationError(
            "Brier times must be strictly increasing (sorted, with no duplicates)."
        )
    return times


def _supported_times(times: np.ndarray, durations: np.ndarray) -> tuple[np.ndarray, bool]:
    """Keep only eval times within the cohort's follow-up; warn VAL002 for any dropped."""
    max_follow = float(durations.max())
    valid = times[times < max_follow]
    dropped = len(valid) < len(times)
    if dropped:
        warnings.warn(
            f"{VAL002_HORIZON_SUPPORT}: requested Brier time(s) >= the supported follow-up "
            f"({max_follow:.1f}); those points were dropped.",
            UserWarning,
            stacklevel=3,
        )
    if valid.size == 0:
        raise TenureValidationError(
            f"all requested Brier times exceed the test cohort's follow-up ({max_follow:.1f}); "
            "choose earlier times."
        )
    return valid, dropped


def _censoring_km(durations: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate of censoring survival G(t) under the event-before-censoring tie rule.

    Standard survival convention: when a churn (event == 1) and a censoring (event == 0) occur at
    the same time u, the churn happens strictly before the censoring (Kvamme & Borgan 2023, JMLR).
    Therefore subjects churning at u have already exited before censoring at u and are NOT in the
    censoring risk set at u: ``n_risk(u) = #{T_i >= u} - #{T_i == u, E_i == 1}``. When there are no
    event/censoring ties, this equals ``KaplanMeierFitter().fit(durations, 1 - events)`` exactly.
    """
    censored = events == 0
    if not censored.any():
        return np.array([0.0]), np.array([1.0])
    sorted_all = np.sort(durations)
    times, d_c = np.unique(durations[censored], return_counts=True)
    # At risk for censoring at u: survived past u (T > u) or censored at u (excludes events at u).
    n_gt = len(durations) - np.searchsorted(sorted_all, times, side="right")
    n_risk = n_gt + d_c
    surv = np.cumprod(1.0 - d_c / n_risk)
    return times, surv


def _ipcw_brier_scores(durations, events, estimate, times) -> np.ndarray:
    """Time-dependent IPCW Brier score at each ``times`` point (Graf et al. 1999).

    Uses the standard event-before-censoring tie convention (Kvamme & Borgan 2023):
    - Censoring survival ``G`` excludes events tied at ``u`` from the censoring risk set at ``u``.
    - Each uncensored event at ``T_i <= t`` is weighted by ``1 / G(T_i-)`` (the left-limit strictly
      before ``T_i``, because the event precedes any censoring tied at ``T_i``).
    - Each subject still at risk past ``t`` (``T_i > t``) is weighted by ``1 / G(t)`` (right-limit).
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    n = len(durations)
    g_times, g_surv = _censoring_km(durations, events)

    # Left-continuous G(T_i-) for events (last jump strictly < T_i; 1.0 before the first jump).
    idx_left = np.searchsorted(g_times, durations, side="left") - 1
    g_dur_minus = np.where(idx_left >= 0, g_surv[np.clip(idx_left, 0, None)], 1.0)
    # Right-continuous G(t_j) for survivors past t_j (last jump <= t_j; 1.0 before the first jump).
    idx_right = np.searchsorted(g_times, times, side="right") - 1
    g_t = np.where(idx_right >= 0, g_surv[np.clip(idx_right, 0, None)], 1.0)
    w_event = np.where(g_dur_minus > 0, 1.0 / np.where(g_dur_minus > 0, g_dur_minus, 1.0), 0.0)

    scores = np.empty(len(times))
    for j, t in enumerate(times):
        s_t = estimate[:, j]
        had_event_by_t = (durations <= t) & (events == 1)
        at_risk_after_t = durations > t
        gt = g_t[j]
        term_dead = (s_t**2) * had_event_by_t * w_event
        term_alive = ((1.0 - s_t) ** 2) * at_risk_after_t * (1.0 / gt if gt > 0 else 0.0)
        scores[j] = float((term_dead + term_alive).sum() / n)
    return scores


def _eval_arrays(test_cohort):
    table = test_cohort.table
    return (
        table["eval_duration"].to_numpy(dtype=float),
        table["eval_event"].to_numpy(dtype=int),
    )


def _brier_metadata(model, test_cohort, times, *, n_extrapolated, support_warning) -> dict:
    train_design = getattr(model, "design", None)
    n_cells = int(test_cohort.n) * len(times)
    return {
        "prediction_time": test_cohort.prediction_time,
        "censoring_method": "ipcw",
        "model_type": type(model).__name__,
        "times": [float(t) for t in times],
        "n_train_subjects": (
            int(train_design.canonical[ID].nunique()) if train_design is not None else None
        ),
        "n_test": int(test_cohort.n),
        "n_extrapolated": int(n_extrapolated),  # scored cells held flat beyond model support
        "pct_extrapolated": (n_extrapolated / n_cells) if n_cells else 0.0,
        "warnings": [VAL002_HORIZON_SUPPORT] if support_warning else [],
    }


def brier(model, test_cohort, times, *, future_schedule: Any = None) -> ValidationResult:
    """Time-dependent IPCW Brier score of ``model`` on a held-out ``TestCohort`` at each time.

    Lower is better (0 = perfect). Predictions are conditional survival on the eval clock; censoring
    is handled by inverse-probability-of-censoring weighting (event-before-censoring tie rule).
    ``times`` must be finite, > 0, and strictly increasing; times beyond the cohort's follow-up are
    dropped (VAL002). Extrapolation beyond the fitted model's tenure support is always recorded in
    the metadata (``n_extrapolated`` / ``pct_extrapolated``); VAL002 is *warned* only when a
    material fraction extrapolates. Returns a ``ValidationResult`` (``.table`` = [time, brier]).
    """
    times = _validate_times(times)
    durations, events = _eval_arrays(test_cohort)
    times, dropped = _supported_times(times, durations)
    estimate, n_extrap = _conditional_survival_matrix(
        model, test_cohort, times, future_schedule=future_schedule
    )
    pct_extrap = n_extrap / estimate.size if estimate.size else 0.0
    material = pct_extrap >= _EXTRAPOLATION_WARN_FRACTION
    if material:
        warnings.warn(_model_support_warning(pct_extrap), UserWarning, stacklevel=2)
    scores = _ipcw_brier_scores(durations, events, estimate, times)
    metadata = {
        "metric": "brier",
        **_brier_metadata(
            model, test_cohort, times, n_extrapolated=n_extrap, support_warning=dropped or material
        ),
    }
    return ValidationResult(table=pd.DataFrame({"time": times, "brier": scores}), metadata=metadata)


def integrated_brier(model, test_cohort, times, *, future_schedule: Any = None) -> ValidationResult:
    """Integrated Brier Score (IBS): the Brier score averaged over ``times`` (trapezoidal).

    A single-number summary of calibration+discrimination over the horizon; lower is better.
    Requires at least two supported time points. Returns a ``ValidationResult`` (``.estimate`` is
    the IBS).
    """
    times = _validate_times(times)
    if times.size < 2:
        raise TenureValidationError("integrated_brier needs at least 2 time points.")
    durations, events = _eval_arrays(test_cohort)
    times, dropped = _supported_times(times, durations)
    if times.size < 2:
        raise TenureValidationError("fewer than 2 supported time points remain for the IBS.")
    estimate, n_extrap = _conditional_survival_matrix(
        model, test_cohort, times, future_schedule=future_schedule
    )
    pct_extrap = n_extrap / estimate.size if estimate.size else 0.0
    material = pct_extrap >= _EXTRAPOLATION_WARN_FRACTION
    if material:
        warnings.warn(_model_support_warning(pct_extrap), UserWarning, stacklevel=2)
    scores = _ipcw_brier_scores(durations, events, estimate, times)
    span = float(times[-1] - times[0])
    ibs = float(np.sum(np.diff(times) * (scores[:-1] + scores[1:]) / 2.0) / span)

    metadata = {
        "metric": "ibs",
        "estimate": ibs,
        **_brier_metadata(
            model, test_cohort, times, n_extrapolated=n_extrap, support_warning=dropped or material
        ),
    }
    table = pd.DataFrame(
        [{"metric": "ibs", "estimate": ibs, "t_min": float(times[0]), "t_max": float(times[-1])}]
    )
    return ValidationResult(table=table, metadata=metadata)

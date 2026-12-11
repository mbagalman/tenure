"""Cox Proportional Hazards (wraps lifelines) producing curves via the SurvivalFunction interface.

Fit on a StudyDesign carrying ``covariate_cols``; predict survival at covariate profiles. The
predicted curves are returned as a `SurvivalFunction`, so the v0.1 business-output and plotting
layers consume Cox exactly like Kaplan-Meier (A3/A8) -- no rework. Delayed entry flows through.

Cox curves carry point estimates only (no CI band) in v0.2; the GroupCurve CI bounds are set to
the point estimate. Their support (last event time / at-risk) is taken from the training cohort,
so RMST/LTV truncate-and-relabel where the training data thins out.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test

from tenure._frame import ENTRY, EVENT, EXIT, as_estimator_frame, ensure_estimable
from tenure.estimators.survival import GroupCurve, SurvivalFunction
from tenure.exceptions import TenureValidationError

_DURATION = "__duration__"
_EVENT = "__event__"
_ENTRY = "__entry__"


def predict_survival_aligned(fitter, encoded: pd.DataFrame, times=None) -> pd.DataFrame:
    """``fitter.predict_survival_function`` with one column per input row, IN INPUT ORDER.

    A stratified lifelines fit predicts stratum by stratum and returns its columns grouped by
    stratum, not in the order the rows were passed; reading them by position silently pairs
    curves with the wrong rows. Every Tenure call site goes through here, which re-aligns the
    columns to the input rows (positional, so duplicate index labels are safe too).
    """
    frame = encoded.reset_index(drop=True)
    if times is None:
        predicted = fitter.predict_survival_function(frame)
    else:
        predicted = fitter.predict_survival_function(frame, times=times)
    return predicted.loc[:, list(range(len(frame)))]


def require_covariates(table: pd.DataFrame, covariate_cols) -> None:
    """Raise if ``table`` lacks any covariate the model was fitted on."""
    missing = [c for c in covariate_cols if c not in table.columns]
    if missing:
        raise TenureValidationError(
            f"The design is missing covariate column(s) {missing} the model was fitted on. "
            "Build it with the same covariate_cols as the training design."
        )


def _breslow_increments(
    times: np.ndarray, entry: np.ndarray, exit_: np.ndarray, event: np.ndarray, hazard: np.ndarray
) -> np.ndarray:
    """Breslow baseline-hazard increment at each of ``times`` over the ENTRY-AWARE risk set.

    ``dH0(t) = d(t) / sum(hazard_i : entry_i < t <= exit_i)`` -- the same risk-set convention as
    delayed-entry KM, the log-rank test and lifelines' own CoxTimeVaryingFitter. Times with no
    event, or no one at risk, get 0.
    """
    # Subjects observed from tenure 0 are at risk AT 0 (a same-day churn), while delayed-entry
    # subjects join strictly after entry: mapping entry <= 0 to -inf makes entry < t <= exit hold
    # at t == 0 without changing any t > 0 comparison.
    at_risk_from = np.where(entry <= 0.0, -np.inf, entry)
    order_exit = np.argsort(exit_, kind="stable")
    order_entry = np.argsort(at_risk_from, kind="stable")
    cum_exit = np.concatenate([[0.0], np.cumsum(hazard[order_exit])])
    cum_entry = np.concatenate([[0.0], np.cumsum(hazard[order_entry])])
    sorted_exit = exit_[order_exit]
    sorted_entry = at_risk_from[order_entry]
    total = cum_exit[-1]
    # sum over exit >= t  minus  sum over entry >= t  ==  sum over (entry < t <= exit)
    exit_ge = total - cum_exit[np.searchsorted(sorted_exit, times, side="left")]
    entry_ge = total - cum_entry[np.searchsorted(sorted_entry, times, side="left")]
    at_risk = exit_ge - entry_ge
    deaths = np.zeros(len(times))
    is_event = event == 1
    pos = np.searchsorted(times, exit_[is_event])
    np.add.at(deaths, pos, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inc = np.where((deaths > 0) & (at_risk > 0), deaths / at_risk, 0.0)
    return inc


def correct_baseline_for_entry(fitter, frame: pd.DataFrame) -> None:
    """Replace a fitted CoxPHFitter's baseline hazard with the entry-aware Breslow estimate.

    lifelines uses ``entry_col`` for the partial likelihood (so the coefficients are right) but
    builds the Breslow baseline from the reverse cumulative sum over DURATIONS alone, counting a
    subject as at risk at every time before its exit -- including times before it entered. Under
    delayed entry that inflates the risk set, shrinks the baseline hazard and overstates absolute
    survival (and everything downstream: retention, LTV, scoring, validation). This recomputes the
    baseline per stratum on the risk set ``entry < t <= exit`` and writes it back in lifelines' own
    layout (same index and columns), so every prediction path inherits the correction. Without
    delayed entry (all entries 0, exits > 0) the result equals lifelines' baseline.
    """
    base = fitter.baseline_hazard_
    times = base.index.to_numpy(dtype=float)
    hazard = np.exp(
        fitter.predict_log_partial_hazard(frame[fitter.params_.index]).to_numpy(dtype=float)
    )
    # Read from OUR frame (row order known), not fitter.durations: a stratified lifelines fit
    # re-sorts its stored arrays by stratum.
    entry = (
        frame[_ENTRY].to_numpy(dtype=float)
        if _ENTRY in frame.columns
        else np.zeros(len(frame), dtype=float)
    )
    exit_ = frame[_DURATION].to_numpy(dtype=float)
    event = frame[_EVENT].to_numpy(dtype=int)
    corrected = pd.DataFrame(0.0, index=base.index, columns=base.columns)
    if fitter.strata:
        positions = frame.reset_index(drop=True).groupby(fitter.strata, sort=True).indices
        if set(positions) != set(base.columns):
            raise RuntimeError("Stratum labels do not match lifelines' baseline columns.")
        for name, idx in positions.items():
            corrected[name] = _breslow_increments(
                times, entry[idx], exit_[idx], event[idx], hazard[idx]
            )
    else:
        corrected.iloc[:, 0] = _breslow_increments(times, entry, exit_, event, hazard)
    cum = corrected.cumsum()
    cum.columns = fitter.baseline_cumulative_hazard_.columns
    surv = np.exp(-cum)
    surv.columns = fitter.baseline_survival_.columns
    # lifelines' CoxPHFitter is a facade whose __getattr__ forwards to the fitted inner model, and
    # prediction runs on that inner model -- so write there. Assigning on the facade would only
    # shadow the attribute for readers while predictions kept the uncorrected baseline.
    model = fitter.__dict__.get("_model", fitter)
    model.baseline_hazard_ = corrected
    model.baseline_cumulative_hazard_ = cum
    model.baseline_survival_ = surv


def _stratum_baseline_cumhaz_lookup(
    fitter, encoded: pd.DataFrame, *, partial_hazard: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Return ``(times, partial_hazard, [(row_positions, H0_col_array), ...])`` in input order.

    Reads the fitted ``baseline_cumulative_hazard_`` directly per stratum (avoiding materializing
    an ``(n_times x n_rows)`` survival matrix) while enforcing exact stratum-key alignment.
    """
    bch = fitter.baseline_cumulative_hazard_
    times = bch.index.to_numpy(dtype=float)
    ph = (
        np.asarray(partial_hazard, dtype=float)
        if partial_hazard is not None
        else fitter.predict_partial_hazard(encoded).to_numpy(dtype=float)
    )
    raw_strata = fitter.strata
    strata = [raw_strata] if isinstance(raw_strata, str) else list(raw_strata or [])
    if not strata:
        return (
            times,
            ph,
            [(np.arange(len(encoded), dtype=np.int64), bch.iloc[:, 0].to_numpy(dtype=float))],
        )

    col_arrays = {col: bch[col].to_numpy(dtype=float) for col in bch.columns}
    grouped = encoded.reset_index(drop=True).groupby(strata, sort=False).indices
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    for key, idx in grouped.items():
        if key in col_arrays:
            h0 = col_arrays[key]
        elif isinstance(key, tuple) and len(key) == 1 and key[0] in col_arrays:
            h0 = col_arrays[key[0]]
        elif not isinstance(key, tuple) and (key,) in col_arrays:
            h0 = col_arrays[(key,)]
        else:
            raise TenureValidationError(
                f"Unseen stratum {key!r} for strata={strata}; fitted strata are "
                f"{list(bch.columns)}."
            )
        groups.append((np.asarray(idx, dtype=np.int64), h0))
    return times, ph, groups


def survival_at_step(
    fitter,
    encoded: pd.DataFrame,
    t: float,
    chunk: int = 2000,
    *,
    partial_hazard: np.ndarray | None = None,
) -> np.ndarray:
    """Each row's predicted survival at ``t``, read off the right-continuous STEP curve.

    Evaluates ``exp(-H0_stratum(t) * partial_hazard_i)`` directly at the last baseline time at or
    before ``t`` (1.0 before the first) -- mathematically identical to reading the step curve from
    ``predict_survival_aligned`` without materializing an ``(n_times x n_rows)`` matrix.
    Deliberately not lifelines' ``predict_survival_function(times=[t])``, which interpolates the
    baseline linearly between event times.
    """
    del chunk  # retained in signature for backward compatibility
    n = len(encoded)
    if n == 0:
        return np.empty(0, dtype=float)
    times, ph, groups = _stratum_baseline_cumhaz_lookup(
        fitter, encoded, partial_hazard=partial_hazard
    )
    idx = int(np.searchsorted(times, float(t), side="right")) - 1
    if idx < 0:
        return np.ones(n, dtype=float)
    out = np.empty(n, dtype=float)
    for pos, h0_col in groups:
        out[pos] = np.clip(np.exp(-float(h0_col[idx]) * ph[pos]), 0.0, 1.0)
    return out


def forward_survival_at_step(
    fitter,
    encoded: pd.DataFrame,
    t0: np.ndarray,
    horizon: float,
    *,
    partial_hazard: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Conditional step survival ``S_i(t0_i + horizon) / S_i(t0_i)`` directly from baseline ``H0``.

    Returns ``(survival, n_past_support, n_beyond_support)``. Rows with ``t0_i >= cap`` get
    ``NaN`` rather than a spurious flat ``1.0``.
    """
    n = len(encoded)
    if n == 0:
        return np.empty(0, dtype=float), 0, 0
    times, ph, groups = _stratum_baseline_cumhaz_lookup(
        fitter, encoded, partial_hazard=partial_hazard
    )
    cap = float(times[-1]) if times.size else 0.0

    t0_arr = np.asarray(t0, dtype=float)
    past = t0_arr >= cap
    beyond = (~past) & ((t0_arr + float(horizon)) > cap)
    n_past = int(np.sum(past))
    n_beyond = int(np.sum(beyond))

    out = np.full(n, np.nan, dtype=float)
    for pos, h0_col in groups:
        t0_g = t0_arr[pos]
        ok = t0_g < cap
        if not np.any(ok):
            continue
        pos_ok = pos[ok]
        t0_ok = t0_g[ok]
        ph_ok = ph[pos_ok]
        j0 = np.searchsorted(times, t0_ok, side="right") - 1
        j1 = np.searchsorted(times, t0_ok + float(horizon), side="right") - 1
        h0_0 = np.where(j0 >= 0, h0_col[np.maximum(j0, 0)], 0.0)
        h0_1 = np.where(j1 >= 0, h0_col[np.maximum(j1, 0)], 0.0)
        s0 = np.exp(-h0_0 * ph_ok)
        ratio = np.clip(np.exp(-np.maximum(h0_1 - h0_0, 0.0) * ph_ok), 0.0, 1.0)
        out[pos_ok] = np.where(s0 > 0.0, ratio, 0.0)
    return out, n_past, n_beyond


@dataclass
class CoxDiagnosticReport:
    """Proportional-hazards diagnostic: a tidy per-covariate table plus pass/fail helpers."""

    table: pd.DataFrame  # columns: covariate, test_statistic, p_value, status
    threshold: float = 0.05

    @property
    def ok(self) -> bool:
        return not (self.table["status"] == "fail").any()

    @property
    def violations(self) -> list[str]:
        return self.table.loc[self.table["status"] == "fail", "covariate"].tolist()

    def __repr__(self) -> str:
        return (
            f"CoxDiagnosticReport(ok={self.ok}, violations={self.violations}, "
            f"threshold={self.threshold})"
        )


class CoxPH:
    """Cox PH estimator. Fit a design with covariates, then ``predict_survival(profiles)``.

    ``strata`` names categorical covariates to stratify on instead of estimating a coefficient:
    each stratum gets its own baseline hazard while the remaining covariates share one set of
    coefficients. This is the standard remedy when ``proportional_hazards_test`` flags a
    covariate -- refit the SAME design with ``CoxPH(strata=["plan"])`` and the offending
    covariate leaves the PH assumption (and the test) entirely. Strata must be a subset of the
    design's categorical ``covariate_cols``; at least one covariate must remain unstratified.
    """

    def __init__(self, alpha: float = 0.05, penalizer: float = 0.0, strata=None) -> None:
        self.alpha = alpha
        self.penalizer = penalizer
        self.strata = [strata] if isinstance(strata, str) else list(strata or [])
        self._fitter: CoxPHFitter | None = None
        self._design = None
        self._support: tuple | None = None
        self._training_frame: pd.DataFrame | None = None

    def _validate_strata(self, design) -> None:
        mappings = design.covariate_mappings
        for col in self.strata:
            if col not in mappings:
                raise TenureValidationError(
                    f"Stratum {col!r} is not a covariate_col on the design (got "
                    f"{list(mappings)}). Strata are drawn from covariate_cols so the "
                    "detect-then-stratify remedy reuses the same StudyDesign."
                )
            if mappings[col]["kind"] != "categorical":
                raise TenureValidationError(
                    f"Stratum {col!r} is numeric; stratification needs discrete levels. "
                    "Bin it into a categorical column first if you mean to stratify on it."
                )
        if len(self.strata) >= len(mappings):
            raise TenureValidationError(
                "All covariates are stratified away; at least one must remain to estimate "
                "coefficients. Drop a stratum or add a covariate."
            )

    def _encode_with_strata(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Encode covariates, replacing each stratum's one-hot columns with its raw labels.

        ``encode_covariates`` runs first on everything so its unknown-level guard still protects
        strata; the stratum's dummy columns are then swapped for the raw column lifelines'
        ``strata=`` machinery consumes.
        """
        encoded = self._design.encode_covariates(raw)
        mappings = self._design.covariate_mappings
        for col in self.strata:
            dummies = [f"{col}_{level}" for level in mappings[col]["levels"][1:]]
            encoded = encoded.drop(columns=[d for d in dummies if d in encoded.columns])
            encoded[col] = raw[col].astype(str).to_numpy()
        return encoded

    def fit(self, design) -> CoxPH:
        ensure_estimable(design)
        if not getattr(design, "covariate_cols", None):
            raise TenureValidationError(
                "CoxPH requires covariate_cols on the StudyDesign "
                "(build it with covariate_cols=[...])."
            )
        self._design = design
        if self.strata:
            self._validate_strata(design)
        table = design.derive()
        frame = self._encode_with_strata(table) if self.strata else design.encode_covariates(table)
        frame[_DURATION] = table[EXIT].to_numpy(dtype=float)
        frame[_EVENT] = table[EVENT].to_numpy(dtype=int)
        entry_vals = table[ENTRY].to_numpy(dtype=float)
        has_entry = bool(design.entry_modeled or (entry_vals > 0.0).any())
        if has_entry:
            frame[_ENTRY] = entry_vals

        fitter = CoxPHFitter(alpha=self.alpha, penalizer=self.penalizer)
        fitter.fit(
            frame,
            duration_col=_DURATION,
            event_col=_EVENT,
            entry_col=_ENTRY if has_entry else None,
            strata=self.strata or None,
        )
        if has_entry:
            correct_baseline_for_entry(fitter, frame)
        self._fitter = fitter
        self._support = self._training_support(table)
        self._training_frame = frame
        return self

    @staticmethod
    def _training_support(table: pd.DataFrame) -> tuple:
        ef = as_estimator_frame(table)
        kmf = KaplanMeierFitter().fit(
            durations=ef.duration, event_observed=ef.event, entry=ef.entry
        )
        event_table = kmf.event_table
        risk_times = event_table.index.to_numpy(dtype=float)
        n_at_risk = event_table["at_risk"].to_numpy(dtype=float)
        events = risk_times[event_table["observed"].to_numpy(dtype=float) > 0]
        last_event_time = float(events.max()) if events.size else 0.0
        return risk_times, n_at_risk, last_event_time

    def _require_fitted(self) -> None:
        if self._fitter is None:
            raise RuntimeError("CoxPH is not fitted yet; call .fit(design) first.")

    @property
    def fitter(self) -> CoxPHFitter:
        """The underlying fitted lifelines CoxPHFitter (coefficients, summary, etc.)."""
        self._require_fitted()
        return self._fitter

    @property
    def design(self):
        """The StudyDesign this model was fit on."""
        self._require_fitted()
        return self._design

    @property
    def summary(self) -> pd.DataFrame:
        """Backend-neutral tidy coefficient table with Wald CIs on both scales.

        Columns: ``covariate``, ``coef``, ``se``, ``z``, ``p_value``,
        ``coef_ci_lower``, ``coef_ci_upper`` (``1 - alpha`` Wald bounds on ``coef``),
        ``hazard_ratio`` (``exp(coef)``), ``hazard_ratio_ci_lower``,
        ``hazard_ratio_ci_upper`` (``exp`` of the coefficient CI bounds).
        """
        self._require_fitted()
        s = self._fitter.summary
        ci = self._fitter.confidence_intervals_
        coef_ci_lower = ci.iloc[:, 0].to_numpy(dtype=float)
        coef_ci_upper = ci.iloc[:, 1].to_numpy(dtype=float)
        with np.errstate(over="ignore"):
            hr_ci_lower = np.exp(coef_ci_lower)
            hr_ci_upper = np.exp(coef_ci_upper)
        return pd.DataFrame(
            {
                "covariate": [str(i) for i in s.index],
                "coef": s["coef"].to_numpy(dtype=float),
                "se": s["se(coef)"].to_numpy(dtype=float),
                "z": s["z"].to_numpy(dtype=float),
                "p_value": s["p"].to_numpy(dtype=float),
                "coef_ci_lower": coef_ci_lower,
                "coef_ci_upper": coef_ci_upper,
                "hazard_ratio": s["exp(coef)"].to_numpy(dtype=float),
                "hazard_ratio_ci_lower": hr_ci_lower,
                "hazard_ratio_ci_upper": hr_ci_upper,
            }
        )

    def encode_for_prediction(self, design) -> pd.DataFrame:
        """Encode a design's covariates, aligned to the fitted model's columns (missing -> 0).

        For a stratified model the strata columns ride along as raw labels -- lifelines needs
        them to pick each row's baseline hazard.
        """
        self._require_fitted()
        table = design.derive()
        require_covariates(table, self._design.covariate_cols)
        # Encode with the FITTED design's level mappings, never the new design's: a design whose
        # own levels differ (a subset missing the baseline level, or an unseen level) would
        # otherwise be one-hot encoded against a different baseline and silently mis-scored.
        encoded = (
            self._encode_with_strata(table)
            if self.strata
            else self._design.encode_covariates(table)
        )
        aligned = encoded.reindex(columns=self._fitter.params_.index, fill_value=0.0)
        for col in self.strata:
            aligned[col] = encoded[col].to_numpy()
        return aligned

    def predict_survival(self, profiles) -> SurvivalFunction:
        """Predicted survival per covariate profile (raw labels) as a SurvivalFunction.

        ``profiles`` is a DataFrame of raw covariate values (one row per profile). Curves are
        labeled by the frame's index, or by a stringified row when the index is a default range.
        For a stratified model each profile's curve uses its own stratum's baseline hazard (the
        support arrays remain the pooled training cohort's, as for the unstratified model).
        """
        self._require_fitted()
        profiles = self._as_frame(profiles)
        missing = [c for c in self.strata if c not in profiles.columns]
        if missing:
            raise TenureValidationError(
                f"Stratified model: profiles must include the strata column(s) {missing} so each "
                "row selects its baseline hazard."
            )
        encoded = (
            self._encode_with_strata(profiles)
            if self.strata
            else self._design.encode_covariates(profiles)
        )
        predicted = predict_survival_aligned(self._fitter, encoded)
        labels = self._profile_labels(profiles)
        risk_times, n_at_risk, last_event_time = self._support

        curves: dict[str, GroupCurve] = {}
        for i, label in enumerate(labels):
            times = predicted.index.to_numpy(dtype=float)
            survival = predicted.iloc[:, i].to_numpy(dtype=float)
            if times[0] > 0.0:
                times = np.insert(times, 0, 0.0)
                survival = np.insert(survival, 0, 1.0)
            curves[label] = GroupCurve(
                times=times,
                survival=survival,
                ci_lower=survival.copy(),
                ci_upper=survival.copy(),
                median=self._median(times, survival),
                risk_times=risk_times,
                n_at_risk=n_at_risk,
                last_event_time=last_event_time,
            )
        return SurvivalFunction(curves, time_unit=self._design.time_unit)

    def profile_grid(self, vary: str) -> pd.DataFrame:
        """Profiles varying one categorical covariate over its levels, others at reference/mean.

        Index = the varied levels, so ``predict_survival(profile_grid("plan"))`` yields one curve
        per plan level -- a Cox analogue of grouped Kaplan-Meier comparison.
        """
        self._require_fitted()
        mappings = self._design.covariate_mappings
        if vary not in mappings:
            raise TenureValidationError(f"{vary!r} is not a covariate_col; got {list(mappings)}.")
        if mappings[vary]["kind"] != "categorical":
            raise TenureValidationError(
                f"profile_grid varies categorical covariates only; {vary!r} is numeric."
            )
        table = self._design.derive()
        base = {
            col: (
                float(pd.to_numeric(table[col]).mean()) if m["kind"] == "numeric" else m["baseline"]
            )
            for col, m in mappings.items()
        }
        levels = mappings[vary]["levels"]
        rows = [{**base, vary: level} for level in levels]
        return pd.DataFrame(rows, index=[str(level) for level in levels])

    def proportional_hazards_test(
        self, *, time_transform: str = "rank", threshold: float = 0.05, warn: bool = True
    ) -> CoxDiagnosticReport:
        """Schoenfeld-residual test of the PH assumption per covariate (matches lifelines).

        Returns a CoxDiagnosticReport (status pass/fail at ``threshold``) and emits a warning when
        any covariate fails (unless ``warn=False``). A fitted-model diagnostic, not a study-design
        audit check (DV2-4).

        Note: lifelines cannot compute Schoenfeld residuals for left-truncated (entry) fits, so the
        test refits without the entry column -- identical when there is no delayed entry, a close
        approximation otherwise (the only way lifelines exposes the test).

        On a stratified model the test covers only the estimated (non-strata) covariates:
        a stratified covariate has no coefficient and no PH assumption to violate -- which is
        exactly why stratifying is the remedy when this test flags it.
        """
        self._require_fitted()
        frame = self._training_frame.drop(columns=[_ENTRY], errors="ignore")
        fitter = CoxPHFitter(penalizer=self.penalizer)
        fitter.fit(frame, duration_col=_DURATION, event_col=_EVENT, strata=self.strata or None)
        result = proportional_hazard_test(fitter, frame, time_transform=time_transform)
        summary = result.summary
        covariates = [str(i[0]) if isinstance(i, tuple) else str(i) for i in summary.index]
        p_value = summary["p"].to_numpy(dtype=float)
        table = pd.DataFrame(
            {
                "covariate": covariates,
                "test_statistic": summary["test_statistic"].to_numpy(dtype=float),
                "p_value": p_value,
                "status": np.where(p_value < threshold, "fail", "pass"),
            }
        )
        report = CoxDiagnosticReport(table=table, threshold=threshold)
        if warn and not report.ok:
            raw = sorted({self._raw_covariate(v) for v in report.violations})
            categorical = [
                c for c in raw if self._design.covariate_mappings[c]["kind"] == "categorical"
            ]
            remedy = (
                f"refit stratified on the offending categorical covariate "
                f"(CoxPH(strata={categorical!r})) or move to a time-varying model"
                if categorical
                else "move to a time-varying model (or bin and stratify the numeric covariate)"
            )
            warnings.warn(
                f"Proportional-hazards assumption may be violated for {report.violations} "
                f"(Schoenfeld p < {threshold}). Remedies: {remedy}.",
                stacklevel=2,
            )
        return report

    def _raw_covariate(self, encoded_name: str) -> str:
        """Map an encoded column (e.g. ``plan_premium``) back to its raw covariate (``plan``)."""
        for col, mapping in self._design.covariate_mappings.items():
            if encoded_name == col:
                return col
            if mapping["kind"] == "categorical" and any(
                encoded_name == f"{col}_{level}" for level in mapping["levels"][1:]
            ):
                return col
        return encoded_name

    @staticmethod
    def _as_frame(profiles) -> pd.DataFrame:
        if isinstance(profiles, pd.DataFrame):
            return profiles
        if isinstance(profiles, dict):
            return pd.DataFrame([profiles])
        return pd.DataFrame(profiles)

    def _profile_labels(self, profiles: pd.DataFrame) -> list[str]:
        if isinstance(profiles.index, pd.RangeIndex):
            cov = self._design.covariate_cols
            return [
                "|".join(f"{c}={profiles.iloc[i][c]}" for c in cov) for i in range(len(profiles))
            ]
        return [str(x) for x in profiles.index]

    @staticmethod
    def _median(times: np.ndarray, survival: np.ndarray) -> float:
        below = np.where(survival <= 0.5)[0]
        return float(times[below[0]]) if below.size else float("inf")

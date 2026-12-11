"""Individual churn-risk scoring & ranking (v0.2; DV2-3).

`churn_risk_scores` turns a fitted Cox model into a per-customer risk table -- the first
prediction output. It carries the audited-design provenance, like SummaryReport.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from tenure._frame import EXIT, ID
from tenure.estimators.cox import forward_survival_at_step, survival_at_step
from tenure.estimators.discrete_hazard import DiscreteHazard
from tenure.exceptions import TenureValidationError
from tenure.outputs._common import audit_verdict, validate_horizon

_SCORE_COLUMNS = ["id", "risk_score", "survival_at_horizon", "risk_percentile"]
_HORIZON_CLOCKS = ("tenure", "forward")


def _cox_forward_survival(
    fitter,
    encoded: pd.DataFrame,
    t0: np.ndarray,
    horizon: float,
    *,
    partial_hazard: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Conditional step survival ``S_i(t0_i + horizon) / S_i(t0_i)`` for CoxPH."""
    return forward_survival_at_step(fitter, encoded, t0, horizon, partial_hazard=partial_hazard)


def _warn_scoring_support(
    *,
    n_total: int,
    n_past: int,
    n_beyond: int,
    horizon: float,
    horizon_clock: str,
    time_unit: str,
    model_type: str,
) -> None:
    if n_past == 0 and n_beyond == 0:
        return
    parts: list[str] = []
    if n_past > 0:
        if model_type == "DiscreteHazard":
            parts.append(
                f"{n_past} of {n_total} customer(s) already have current tenure at or beyond the "
                "fitted model's supported tenure, so their forward survival_at_horizon and "
                "risk_score are NaN rather than an extrapolated 1.0 / 0.0"
            )
        else:
            parts.append(
                f"{n_past} of {n_total} customer(s) already have current tenure at or beyond the "
                "fitted model's supported tenure, so their forward survival_at_horizon is NaN "
                "rather than an extrapolated 1.0 (risk_score remains the time-invariant partial "
                "hazard)"
            )
    if n_beyond > 0:
        if horizon_clock == "forward":
            parts.append(
                f"{n_beyond} of {n_total} customer(s) have t0 + {horizon:g} {time_unit}s beyond "
                "the fitted model's supported tenure, so survival is held flat past support"
            )
        else:
            parts.append(
                f"requested tenure horizon {horizon:g} {time_unit}s exceeds supported tenure for "
                f"{n_beyond} of {n_total} customer(s), so survival is held flat past support"
            )
    warnings.warn(
        "TNR005: " + "; ".join(parts) + ". Use a shorter horizon, a parametric/hybrid tail, "
        "or a model trained on longer tenure support.",
        UserWarning,
        stacklevel=3,
    )


@dataclass
class RiskScores:
    """Per-customer churn-risk scores (`.table`) plus provenance/context (`.metadata`)."""

    table: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    def to_csv(self, path=None) -> str:
        header = "".join(f"# {key}: {value}\n" for key, value in self.metadata.items())
        csv = header + self.table.to_csv(index=False)
        if path is not None:
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(csv)
        return csv

    def __repr__(self) -> str:
        return (
            f"RiskScores(n={len(self.table)}, horizon={self.metadata.get('horizon')}, "
            f"audit_verdict={self.metadata.get('audit_verdict')!r})"
        )


def churn_risk_scores(
    cox: Any,
    design: Any = None,
    *,
    horizon: float = 365.0,
    audit_report: Any = None,
    horizon_clock: str = "tenure",
    future_schedule: Any = None,
) -> RiskScores:
    """Score each customer in ``design`` (default: the model's training design) with a fitted
    ``CoxPH`` or ``DiscreteHazard`` model.

    Returns a `RiskScores` whose `.table` is tidy `[id, risk_score, survival_at_horizon,
    risk_percentile]`:
    - ``risk_score``: higher = riskier. For ``CoxPH``, the Cox partial hazard ratio
      ``exp(beta^T X)``; for ``DiscreteHazard``, the horizon-specific churn probability
      ``1 - survival_at_horizon`` (non-proportional across billing cadences and renewal phases).
    - ``survival_at_horizon``: predicted survival probability read off the right-continuous step
      curve. Controlled by ``horizon_clock``:
      - ``"tenure"`` (default): cohort survival ``S_i(horizon)`` measured from signup ``t = 0``.
      - ``"forward"``: conditional survival ``S_i(t0_i + horizon) / S_i(t0_i)`` measured forward
        from each customer's current tenure ``t0_i`` (matching ``TestCohort``'s eval clock and
        ``residual_ltv``).
    - ``risk_percentile``: ``rank(pct=True)`` of ``risk_score`` within the cohort, in ``[0, 1]``.

    Args:
        cox: A fitted :class:`CoxPH` or :class:`DiscreteHazard` estimator.
        design: The :class:`StudyDesign` to score (defaults to the model's training design).
        horizon: Scoring horizon in the model's ``time_unit`` (finite and > 0).
        audit_report: Optional :class:`AuditReport` recorded as provenance in metadata.
        horizon_clock: ``"tenure"`` (from signup, default) or ``"forward"`` (forward from each
            customer's current tenure ``exit_tenure``). ``DiscreteHazard`` requires the scoring
            design's ``time_unit`` to match the model's for both clocks; ``CoxPH`` requires
            matching ``time_unit`` for ``"forward"`` scoring (``"tenure"`` evaluates ``horizon``
            on the model's ``time_unit``).
        future_schedule: Optional explicit future cadence switch schedule (``DiscreteHazard``
            only; default ``None`` holds each customer's as-of-scoring cadence constant).
    """
    if horizon_clock not in _HORIZON_CLOCKS:
        raise TenureValidationError(
            f"horizon_clock must be one of {list(_HORIZON_CLOCKS)}; got {horizon_clock!r}."
        )
    horizon = validate_horizon(horizon)

    if isinstance(cox, DiscreteHazard):
        cox._require_fitted()
        design = design if design is not None else cox.design
        if cox.design.time_unit != design.time_unit:
            raise TenureValidationError(
                f"time_unit mismatch: model was fitted in {cox.design.time_unit!r} but design "
                f"uses {design.time_unit!r}."
            )
        table = design.derive()
        if getattr(design, "interval", False):
            # One prediction-time row per customer: terminal (latest as-of-scoring) interval.
            terminal = (table[EXIT] == table.groupby(ID)[EXIT].transform("max")).to_numpy()
            table = (
                table.loc[terminal].drop_duplicates(subset=[ID], keep="last").reset_index(drop=True)
            )
        t0 = table[EXIT].to_numpy(dtype=float)
        prof = table.copy()
        cust_labels = [f"__score_{i}" for i in range(len(prof))]
        prof.index = pd.Index(cust_labels)
        sf = cox.predict_survival(prof, future_schedule=future_schedule)

        survival_at_horizon = np.empty(len(prof), dtype=float)
        n_past_support = 0
        n_beyond_support = 0
        for i, label in enumerate(cust_labels):
            curve = sf.curve(label)
            cap = float(curve.support_end if curve.support_end is not None else curve.times[-1])
            if horizon_clock == "tenure":
                if horizon > cap:
                    n_beyond_support += 1
                survival_at_horizon[i] = float(curve.at(np.array([horizon]))[0][0])
            else:
                if t0[i] >= cap:
                    survival_at_horizon[i] = np.nan
                    n_past_support += 1
                else:
                    if t0[i] + horizon > cap:
                        n_beyond_support += 1
                    s0 = float(curve.at(np.array([t0[i]]))[0][0])
                    s1 = float(curve.at(np.array([t0[i] + horizon]))[0][0])
                    survival_at_horizon[i] = float(np.clip(s1 / s0, 0.0, 1.0)) if s0 > 0.0 else 0.0
        _warn_scoring_support(
            n_total=len(prof),
            n_past=n_past_support,
            n_beyond=n_beyond_support,
            horizon=float(horizon),
            horizon_clock=horizon_clock,
            time_unit=cox.design.time_unit,
            model_type="DiscreteHazard",
        )
        risk_score = 1.0 - survival_at_horizon

        scores = pd.DataFrame(
            {
                "id": table[ID].to_numpy(),
                "risk_score": risk_score,
                "survival_at_horizon": survival_at_horizon,
                "risk_percentile": pd.Series(risk_score).rank(pct=True).to_numpy(),
            }
        )[_SCORE_COLUMNS]
        metadata = {
            "horizon": float(horizon),
            "horizon_clock": horizon_clock,
            "time_unit": cox.design.time_unit,
            "model_type": "DiscreteHazard",
            "n_customers": int(len(scores)),
            "n_past_support": int(n_past_support),
            "n_beyond_support": int(n_beyond_support),
            "covariates": list(cox.design.covariate_cols),
            "audit_verdict": audit_verdict(audit_report),
        }
        return RiskScores(table=scores, metadata=metadata)

    if future_schedule is not None:
        raise TenureValidationError("future_schedule is only supported for DiscreteHazard.")
    if not hasattr(getattr(cox, "fitter", None), "predict_survival_function"):
        raise TenureValidationError(
            "churn_risk_scores needs a static Cox model (CoxPH) or DiscreteHazard: "
            "survival_at_horizon requires per-subject survival curves, which a time-varying "
            "fitter cannot produce from a single covariate row. For a TimeVaryingCox use "
            ".risk_scores() (per-interval risk) or .predict_survival(path) for a covariate path."
        )
    design = design if design is not None else cox.design
    model_time_unit = cox.design.time_unit
    if horizon_clock == "forward" and design.time_unit != model_time_unit:
        raise TenureValidationError(
            f"time_unit mismatch: model was fitted in {model_time_unit!r} but design "
            f"uses {design.time_unit!r}."
        )
    table = design.derive()
    encoded = cox.encode_for_prediction(design)
    if getattr(design, "interval", False):
        # Parity with DiscreteHazard and residual_ltv: one as-of-scoring row per customer.
        terminal = (table[EXIT] == table.groupby(ID)[EXIT].transform("max")).to_numpy()
        keep_idx = table.loc[terminal].drop_duplicates(subset=[ID], keep="last").index
        table = table.loc[keep_idx].reset_index(drop=True)
        encoded = encoded.loc[keep_idx].reset_index(drop=True)

    risk_score = cox.fitter.predict_partial_hazard(encoded).to_numpy(dtype=float)
    n_past_support = 0
    n_beyond_support = 0
    if horizon_clock == "tenure":
        survival_at_horizon = survival_at_step(
            cox.fitter, encoded, float(horizon), partial_hazard=risk_score
        )
        risk_times = getattr(cox, "_support", (None,))[0]
        if (
            risk_times is not None
            and len(risk_times) > 0
            and float(horizon) > float(risk_times[-1])
        ):
            n_beyond_support = len(encoded)
    else:
        t0 = table[EXIT].to_numpy(dtype=float)
        survival_at_horizon, n_past_support, n_beyond_support = _cox_forward_survival(
            cox.fitter, encoded, t0, float(horizon), partial_hazard=risk_score
        )
    _warn_scoring_support(
        n_total=len(encoded),
        n_past=n_past_support,
        n_beyond=n_beyond_support,
        horizon=float(horizon),
        horizon_clock=horizon_clock,
        time_unit=model_time_unit,
        model_type="CoxPH",
    )

    scores = pd.DataFrame(
        {
            "id": table[ID].to_numpy(),
            "risk_score": risk_score,
            "survival_at_horizon": survival_at_horizon,
            "risk_percentile": pd.Series(risk_score).rank(pct=True).to_numpy(),
        }
    )[_SCORE_COLUMNS]

    metadata = {
        "horizon": float(horizon),
        "horizon_clock": horizon_clock,
        "time_unit": model_time_unit,
        "n_customers": int(len(scores)),
        "n_past_support": int(n_past_support),
        "n_beyond_support": int(n_beyond_support),
        "covariates": list(cox.design.covariate_cols),
        "audit_verdict": audit_verdict(audit_report),
    }
    return RiskScores(table=scores, metadata=metadata)

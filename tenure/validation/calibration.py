"""Calibration (reliability) of predicted survival at a horizon (v0.4 Slice 4, A10/DV4-9).

For a chosen ``horizon`` on the eval clock, each test subject gets a predicted survival probability;
subjects are grouped into quantile bins of that prediction, and within each bin the OBSERVED
survival is the Kaplan-Meier estimate at the horizon (so right-censoring is handled, not ignored). A
well-calibrated model lands on the diagonal -- predicted == observed. Returns a ``ValidationResult``
the reporting layer plots; compute stays separate from the plot (A10).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from tenure.exceptions import TenureValidationError
from tenure.validation.metrics import (
    _EXTRAPOLATION_WARN_FRACTION,
    _conditional_survival_matrix,
    _model_support_warning,
)
from tenure.validation.result import VAL002_HORIZON_SUPPORT, ValidationResult


def calibration(
    model,
    test_cohort,
    *,
    horizon: float,
    n_bins: int = 10,
    future_schedule: Any = None,
) -> ValidationResult:
    """Predicted-vs-observed survival at ``horizon``, binned by predicted survival.

    ``.table`` has one row per bin: ``bin``, ``mean_predicted``, ``observed`` (KM at the horizon),
    and ``n``. ``.metadata['calibration_error']`` is the support-weighted mean
    ``|mean_predicted - observed|`` (0 = perfectly calibrated). Like Brier, extrapolation beyond the
    fitted model's tenure support is recorded (``n_extrapolated`` / ``pct_extrapolated``) and a
    material fraction emits VAL002 -- so a tidy-looking diagram cannot hide extrapolated points.
    """
    horizon = float(horizon)
    if not np.isfinite(horizon) or horizon <= 0.0:
        raise TenureValidationError(
            "calibration horizon must be finite and > 0 (a post-cutoff eval-clock duration)."
        )
    if n_bins < 2:
        raise TenureValidationError("calibration n_bins must be >= 2.")

    estimate, n_extrapolated = _conditional_survival_matrix(
        model, test_cohort, np.array([horizon]), future_schedule=future_schedule
    )
    pct_extrapolated = n_extrapolated / estimate.size if estimate.size else 0.0
    material = pct_extrapolated >= _EXTRAPOLATION_WARN_FRACTION
    if material:
        warnings.warn(_model_support_warning(pct_extrapolated), UserWarning, stacklevel=2)
    predicted = estimate[:, 0]
    durations = test_cohort.table["eval_duration"].to_numpy(dtype=float)
    events = test_cohort.table["eval_event"].to_numpy(dtype=int)

    frame = pd.DataFrame({"predicted": predicted, "duration": durations, "event": events})
    if frame["predicted"].nunique() < 2:
        # e.g. an overall KM where every subject shares an eval_start -> identical predictions.
        raise TenureValidationError(
            "predicted survival has too few distinct values to form calibration bins; use a model "
            "with varying predictions (e.g. CoxPH with covariates)."
        )
    bins = pd.qcut(frame["predicted"], q=n_bins, duplicates="drop")

    rows = []
    for k, (_label, group) in enumerate(frame.groupby(bins, observed=True)):
        kmf = KaplanMeierFitter().fit(
            group["duration"].to_numpy(), event_observed=group["event"].to_numpy()
        )
        observed = float(np.atleast_1d(np.asarray(kmf.predict(horizon)))[0])
        rows.append(
            {
                "bin": k,
                "mean_predicted": float(group["predicted"].mean()),
                "observed": observed,
                "n": int(len(group)),
            }
        )

    table = pd.DataFrame(rows)
    calibration_error = float(
        np.average(np.abs(table["mean_predicted"] - table["observed"]), weights=table["n"])
    )
    metadata = {
        "metric": "calibration",
        "horizon": horizon,
        "calibration_error": calibration_error,
        "model_type": type(model).__name__,
        "n_bins": int(len(table)),
        "prediction_time": test_cohort.prediction_time,
        "n_test": int(test_cohort.n),
        "n_extrapolated": int(n_extrapolated),  # cells held flat beyond model support
        "pct_extrapolated": float(pct_extrapolated),
        "warnings": [VAL002_HORIZON_SUPPORT] if material else [],
    }
    return ValidationResult(table=table, metadata=metadata)

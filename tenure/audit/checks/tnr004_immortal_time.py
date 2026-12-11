"""TNR004 -- Immortal-time / future-looking covariate (data-driven, WARN only).

For each grouping covariate, a quantile-based shift test (D-S5): the baseline level is the one
with the lowest minimum tenure (earliest-available); any other viable level whose minimum tenure
clears the baseline's 10th percentile AND an absolute floor cannot contain early churners -- a
signature consistent with conditioning on future survival (immortal-time bias).

Honest about its limits: it WARNS ("consistent with"), only inspects ``group_cols``, requires a
minimum sample per level, and is cleared by ``attest_invariant_covariates``. Full prevention
arrives with time-varying covariates (v0.3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tenure._frame import EXIT, unit_factor
from tenure.audit.base import AuditCheck
from tenure.audit.registry import register
from tenure.audit.report import CheckResult, Status

_DELTA_DAYS = 30.0  # absolute minimum tenure gap in days (scaled by design.time_unit)
_N_MIN = 30  # minimum sample per level to assess
_P_LOW = 10.0  # baseline percentile to compare against
_MAX_NUMERIC_LEVELS = 20  # continuous / high-cardinality numeric covariates are not group levels


@register
class ImmortalTimeCheck(AuditCheck):
    id = "TNR004"
    title = "Immortal-time / future-looking covariate"

    def evaluate(self, design) -> CheckResult | None:
        if getattr(design, "interval", False):
            # An interval (counting-process) design encodes a future-looking attribute as a
            # time-varying covariate that flips 0 -> 1 only when it occurs, so the pre-change
            # person-time stays in the X=0 risk set. Immortal-time bias is structurally
            # prevented, not merely warned (DV3-3) -- so the heuristic is superseded here.
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                "Interval (time-varying) design: future-looking attributes enter the risk set "
                "only after they occur, so immortal-time bias is structurally prevented.",
            )

        group_set = set(design.group_cols)
        scan_cols = list(
            dict.fromkeys([*design.group_cols, *getattr(design, "covariate_cols", [])])
        )
        if not scan_cols:
            return None

        attested = set(design.attest_invariant_covariates)
        cols = [c for c in scan_cols if c not in attested]
        if not cols:
            return CheckResult(
                self.id,
                Status.PASS,
                self.title,
                "All grouping covariates are attested time-invariant.",
            )

        table = design.canonical
        tenure = table[EXIT].to_numpy(dtype=float)
        delta = _DELTA_DAYS / unit_factor(getattr(design, "time_unit", "day"))
        flagged: list[str] = []
        for col in cols:
            series = table[col]
            if col not in group_set and self._is_continuous_numeric(series):
                continue
            if self._has_immortal_signature(series, tenure, delta=delta):
                flagged.append(col)

        if flagged:
            return CheckResult(
                self.id,
                Status.WARN,
                self.title,
                f"Covariate(s) {flagged} have a level that appears only for higher-tenure "
                "customers -- a signature consistent with immortal-time bias. Grouped curves may "
                "show an illusory protective effect.",
                remediation=(
                    "If these covariates are genuinely set at origin (time-invariant), pass "
                    "attest_invariant_covariates=[...]. For attributes that change after signup, "
                    "use StudyDesign.from_intervals(...) with TimeVaryingCox or landmark(...)."
                ),
                details={"covariates": flagged},
            )

        return CheckResult(
            self.id,
            Status.PASS,
            self.title,
            "No grouping covariate shows an immortal-time signature.",
        )

    @staticmethod
    def _is_continuous_numeric(series: pd.Series) -> bool:
        """Continuous floats and high-cardinality numeric covariates are not discrete levels.

        Integer-valued floats with at most ``_MAX_NUMERIC_LEVELS`` distinct values (e.g. a
        nullable indicator ``[0.0, 1.0, NaN]`` or float-coded plan factor ``[1.0, 2.0, 3.0]``)
        are treated as discrete codes rather than skipped.
        """
        if pd.api.types.is_bool_dtype(series):
            return False
        if not pd.api.types.is_numeric_dtype(series):
            return False
        if int(series.nunique(dropna=True)) > _MAX_NUMERIC_LEVELS:
            return True
        if pd.api.types.is_float_dtype(series):
            vals = series.to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                return True
            if not np.all(finite == np.trunc(finite)):
                return True
        return False

    @staticmethod
    def _has_immortal_signature(
        series: pd.Series, tenure: np.ndarray, *, delta: float = _DELTA_DAYS
    ) -> bool:
        frame = pd.DataFrame({"level": series.to_numpy(), "tenure": tenure}).dropna(
            subset=["level"]
        )
        if frame.empty:
            return False
        grouped = frame.groupby("level", observed=True)["tenure"].agg(["count", "min"])
        viable = grouped[grouped["count"] >= _N_MIN]
        if len(viable) < 2:
            return False
        baseline = viable["min"].idxmin()
        base_tenures = frame.loc[frame["level"] == baseline, "tenure"].to_numpy(dtype=float)
        p_low = float(np.percentile(base_tenures, _P_LOW))
        other_mins = viable.drop(index=baseline)["min"]
        return bool(((other_mins > p_low) & (other_mins > delta)).any())

"""Tenure: audit-first survival analysis for B2C customer churn.

Makes statistically sound churn study design the default via a pre-fit bias audit,
wrapping mature survival estimators with business outputs and out-of-time validation.
"""

from __future__ import annotations

from tenure.audit import AuditReport, audit
from tenure.audit.report import CheckResult, Status
from tenure.datasets import load_svod_demo, svod_demo_truth
from tenure.demo import naive_vs_corrected_demo, naive_vs_corrected_immortal_demo
from tenure.estimators import (
    CoxDiagnosticReport,
    CoxPH,
    CumulativeHazardFunction,
    DiscreteHazard,
    GroupCurve,
    HazardCurve,
    HybridGroupCurve,
    KaplanMeier,
    LogRankReport,
    NelsonAalen,
    ParametricGroupCurve,
    ParametricSurvival,
    SurvivalFunction,
    TimeVaryingCox,
    hybrid_survival,
    logrank_test,
)
from tenure.exceptions import (
    AuditBlockedError,
    TenureError,
    TenureValidationError,
)
from tenure.landmark import landmark
from tenure.outputs import (
    ResidualLTV,
    RiskScores,
    SummaryReport,
    churn_risk_scores,
    residual_ltv,
    retention_at,
    rmst,
    summarize,
    survival_weighted_ltv,
)
from tenure.plotting import (
    plot_calibration,
    plot_cumulative_hazard,
    plot_log_log_survival,
    plot_survival,
)
from tenure.study_design import StudyDesign
from tenure.validation import (
    TestCohort,
    ValidationResult,
    brier,
    calibration,
    concordance,
    cross_validate,
    ensure_panel_safe,
    integrated_brier,
    panel_folds,
    random_split,
    temporal_holdout,
)
from tenure.workflow import RetentionResult, RetentionStudy

__version__ = "0.9.6"

__all__ = [
    "StudyDesign",
    "RetentionStudy",
    "RetentionResult",
    "KaplanMeier",
    "NelsonAalen",
    "CoxPH",
    "CoxDiagnosticReport",
    "DiscreteHazard",
    "TimeVaryingCox",
    "ParametricSurvival",
    "ParametricGroupCurve",
    "hybrid_survival",
    "HybridGroupCurve",
    "SurvivalFunction",
    "GroupCurve",
    "CumulativeHazardFunction",
    "HazardCurve",
    "logrank_test",
    "LogRankReport",
    "retention_at",
    "rmst",
    "survival_weighted_ltv",
    "residual_ltv",
    "ResidualLTV",
    "summarize",
    "SummaryReport",
    "churn_risk_scores",
    "RiskScores",
    "plot_survival",
    "plot_log_log_survival",
    "plot_cumulative_hazard",
    "audit",
    "AuditReport",
    "CheckResult",
    "Status",
    "AuditBlockedError",
    "TenureError",
    "TenureValidationError",
    "load_svod_demo",
    "svod_demo_truth",
    "naive_vs_corrected_demo",
    "naive_vs_corrected_immortal_demo",
    "landmark",
    "temporal_holdout",
    "random_split",
    "panel_folds",
    "cross_validate",
    "ensure_panel_safe",
    "concordance",
    "brier",
    "integrated_brier",
    "calibration",
    "plot_calibration",
    "TestCohort",
    "ValidationResult",
    "__version__",
]

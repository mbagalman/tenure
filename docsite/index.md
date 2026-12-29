# Tenure

Tenure is a Python library for estimating retention, customer lifetime value (LTV),
and churn risk when you record cancellations or non-renewals. It checks your study
for common sources of bias, including missing churn history and information that
would only become available later in a customer's lifetime.

## Get started

- [Install Tenure](installation.md) with Python 3.10 or newer.
- [Run the quickstart](tutorials/quickstart.md) and interpret your first audit report.
- [Use your own data](tutorials/your-data.md) to estimate retention and LTV from a CSV.
- [Check whether Tenure fits your business](scope.md) if churn is hard to observe.

## How much can missing churn history cost?

Imagine a billing migration that preserved old signup dates but lost cancellations
before the switch. Counting every surviving customer from signup inflates retention.
This example uses simulated streaming subscriptions with a known value, a $12 monthly
margin, and a one-year horizon.

```python
import tenure

result = tenure.naive_vs_corrected_demo()
print(f"Naive LTV:     ${result['naive_ltv']:.2f}")       # $101.16
print(f"Corrected LTV: ${result['corrected_ltv']:.2f}")   # $90.81
print(f"True LTV:      ${result['true_ltv']:.2f}")        # $90.96
print(result["audit"].to_markdown())
```

Accounting for when observation began lowers estimated LTV by **$10.35 per customer**.
The audit explains which assumptions produced the higher estimate.

## Choose a workflow

For retention and LTV, `RetentionStudy.run()` audits the study before fitting
Kaplan-Meier curves. For direct estimator calls, run `tenure.audit(study)` yourself
before fitting. Review warnings and [checks that could not run](audit-catalog.md#not-evaluated-is-not-pass)
before interpreting the results.

See the [glossary](glossary.md) for terminology and the [gallery](gallery/index.md)
for complete analyses. Tenure is in beta. See [API stability](stability.md) and
the [changelog](changelog.md) before upgrading.

## What you can do with it

| Capability | Entry points |
|---|---|
| Define a churn study with explicit semantics | [`StudyDesign.from_event_dates`](reference/study-design.md), `from_status`, `from_intervals` |
| Audit the design for bias before fitting | [`audit`](reference/audit.md) |
| Kaplan-Meier retention curves | [`KaplanMeier`](reference/estimators.md), [`plot_survival`](reference/plotting.md) |
| Business outputs (retention %, RMST, LTV $) | [`retention_at`, `rmst`, `survival_weighted_ltv`, `summarize`](reference/outputs.md) |
| Cox risk modeling + per-customer scoring | [`CoxPH`](reference/estimators.md), [`churn_risk_scores`](reference/outputs.md) |
| Discrete billing cycles, off-cycle churn & upfront LTV | [`DiscreteHazard`](reference/estimators.md), `billing_timing="upfront"`, [gallery](gallery/billing-cycles.md) |
| Time-varying covariates (model changes as they happen) | [`TimeVaryingCox`, `landmark`](reference/estimators.md) |
| Group-difference inference (left-truncation aware) | [`logrank_test`](reference/estimators.md) |
| Project past the data window (long-horizon LTV) | [`ParametricSurvival`, `hybrid_survival`](reference/estimators.md) |
| Handle non-proportional hazards | [`CoxPH(strata=[...])`](reference/estimators.md) |
| Out-of-time validation (C-index, Brier/IBS, calibration) | [`temporal_holdout`, `concordance`, `brier`, `calibration`](reference/validation.md) |
| Variation in discrimination across folds (customer-safe folds) | [`cross_validate`, `panel_folds`](reference/validation.md) |

## License

[MIT](https://github.com/mbagalman/tenure/blob/main/LICENSE).

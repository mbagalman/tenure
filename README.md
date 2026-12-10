# Tenure

**Audit-first survival analysis for B2C customer churn.**

Tenure's thesis: the hard, value-adding part of churn survival analysis is *not* the
estimators -- `lifelines` already nails those. It is getting the **study design** right.
Tenure makes the statistically correct design the default and makes biased designs hard
to produce by accident, via a plain-language **study-design audit** that runs *before*
any number is returned.

> **Status: v0.9.5 (beta -- 1.0 candidate).** Includes the core survival, audit (`TNR001`-`TNR007`),
> discrete billing-cycle (`DiscreteHazard`, mixed cycles, off-cycle churn, upfront vs. pro-rated
> LTV), and out-of-time validation surface. The API freezes at 1.0 under the
> [stability policy](https://mbagalman.github.io/tenure/stability/) once real-world pilot use has
> had a chance to shape it -- see the [roadmap](https://mbagalman.github.io/tenure/roadmap/). Full
> documentation, tutorials, and runnable examples live at
> [mbagalman.github.io/tenure](https://mbagalman.github.io/tenure/).

## Installation

Requires Python 3.10+.

```bash
pip install tenure
```

Or install from source:

```bash
git clone https://github.com/mbagalman/tenure.git
cd tenure
pip install -e .
```

## Why this vs lifelines?

`lifelines` gives you correct *estimators* and assumes you have already built a statistically
valid risk set. In practice that assumption is where most business churn analyses quietly go
wrong -- left-truncation inflates retention and LTV, window-as-origin and immortal-time bias
fabricate effects, informative censoring skews curves. Tenure wraps lifelines for the math and
adds the layer it is missing: a **study-design audit** that makes the correct design the default
and the biased one hard to produce by accident, plus business outputs (retention %, RMST, LTV $)
that carry their audit caveats. Run it *before* you trust a curve.

Churn that is never observed -- customers who just go quiet -- is a different problem (latent
attrition); for that, use a customer-lifetime-value library such as PyMC-Marketing. See
[which tool for which problem](https://mbagalman.github.io/tenure/scope/#which-tool-for-which-problem).

## What the audit checks (TNR001-TNR004, TNR006) + output guards (TNR005)

TNR001-TNR004 and TNR006 are *design-time* checks run by `audit(study)` before any fit. TNR005 is an
*output-time* guard applied during `summarize` / `rmst` / `survival_weighted_ltv` -- it catches
horizons that outrun the data's support at the moment you compute a number, not at design time.

**What the audit can and cannot see.** The checks read your data *and what you declare about
it*. Some facts are not in the data at all -- above all, whether your churn records reach back
to every customer's signup. Churns that were never recorded leave no rows. Sometimes their
absence still shows -- no churn at all before some date, while thousands of customers were
active -- and TNR006 looks for exactly that. But a cut can leave no trace, so Tenure does not
rely on detection: it makes you answer, and a check that needs an answer you have not given is
reported as **not evaluated** (`report.not_evaluated`, with the declaration it needs) rather
than quietly passed.

| Check | Bias | When / Default |
|---|---|---|
| **TNR001** | Left-truncation / delayed entry -- event history that does not reach back to a customer's origin (a "Window-Cut" study, e.g. a billing migration) must be modeled with delayed entry, or retention/LTV are biased upward. The audit cannot tell from the data whether history is complete; with `analysis_start` it counts the customers affected and asks, and your answer decides. | warn (asks); block when declared incomplete and not modeled; not evaluated without `analysis_start` |
| **TNR002** | Time-origin confusion -- using the observation-window start as t=0 instead of true signup (detected as origins piled up on `analysis_start`). | block; not evaluated without `analysis_start` |
| **TNR003** | Event/censoring mislabeling -- unmapped exit statuses (status schema), and a warning when a non-churn exit is mapped to `censored` (informative censoring). | block / warn |
| **TNR004** | Immortal-time -- a covariate level that only appears for higher-tenure customers (a data-driven quantile shift test). On an interval/time-varying design the bias is structurally prevented, so this passes. | warn |
| **TNR006** | Event-history gap -- evidence of a window cut in the data itself: no churn recorded before some date, although the churn rate seen afterwards predicts many. Reports the date and the expected count. Evidence, not proof. | warn |
| **TNR005** | Weak / over-extrapolated horizon -- RMST/LTV past the supported horizon are truncated-and-relabeled rather than read off the flat KM tail. | output-time; warn |

Each check is bypassable with `strictness="warn"` and clearable with an explicit attestation
(e.g. `attest_origin_correct=True`) when you know the design is genuinely fine.

## Quickstart

The one-liner that shows why this exists -- the LTV dollars a naive analysis over-states when
it mishandles left-truncation:

```python
import tenure

result = tenure.naive_vs_corrected_demo()        # synthetic SVOD data, seed 0
print(f"naive LTV:      ${result['naive_ltv']:.2f}")
print(f"corrected LTV:  ${result['corrected_ltv']:.2f}")
print(f"true LTV:       ${result['true_ltv']:.2f}")
print(f"over-statement: ${result['ltv_dollar_diff']:.2f} per customer")
print(result["audit"].to_markdown())             # the TNR001 warning that explains the gap
# naive LTV:      $101.16
# corrected LTV:  $90.81
# true LTV:       $90.96
# over-statement: $10.35 per customer
```

Or drive the pieces yourself -- audit a study design, fit Kaplan-Meier, summarize:

```python
df = tenure.load_svod_demo(with_left_truncation=True)
study = tenure.StudyDesign.from_event_dates(
    df, id_col="customer_id", origin_col="signup_date", churn_date_col="churn_date",
    active_as_of="2026-05-31", analysis_start="2024-01-01",
    event_observed_from="2024-01-01",            # model delayed entry -> audit passes
    group_cols=["plan"],
)
report = tenure.audit(study)                      # raises on a blocking design (default)
km = tenure.KaplanMeier().fit(study, by="plan")
summary = tenure.summarize(km, period_margin=12.0, ltv_horizon=365.0, audit_report=report)
print(summary.to_markdown())
```

## Risk modeling (v0.2): Cox, scoring, diagnostics

Move from "how is the cohort retaining" to "which customers are at risk, and why." Declare
covariates on the study design; Cox plugs into the same outputs as Kaplan-Meier.

```python
df = tenure.load_svod_demo(with_left_truncation=False)
study = tenure.StudyDesign.from_event_dates(
    df, id_col="customer_id", origin_col="signup_date", churn_date_col="churn_date",
    active_as_of="2026-05-31", covariate_cols=["plan", "channel"],
)
tenure.audit(study)
cox = tenure.CoxPH().fit(study)

# Survival curves at covariate profiles -> consumed by retention_at / rmst / survival_weighted_ltv:
curves = cox.predict_survival(cox.profile_grid("plan"))
print(tenure.retention_at(curves, [90, 365]))

# Per-customer churn-risk scores (partial hazard) + ranking:
scores = tenure.churn_risk_scores(cox, horizon=365.0)
print(scores.table.sort_values("risk_score", ascending=False).head())

# Is the proportional-hazards assumption respected?
diag = cox.proportional_hazards_test()          # warns if violated; tidy report on .table
print(diag.ok, diag.violations)
# tenure.plot_log_log_survival(km_by_plan)      # visual PH check
```

Nelson-Aalen cumulative hazard is also available (`tenure.NelsonAalen`, `plot_cumulative_hazard`).

## Time-varying covariates (v0.3): the immortal-time fix

Customer risk is driven by behavior that changes over the lifetime -- usage, plan, support
contacts, promos. A static analysis that classifies customers by a *future-looking* attribute
("ever upgraded") credits the upgraded group with the immortal person-time before the upgrade and
invents a protective effect. v0.3 fixes this at the data model: an interval (counting-process)
schema where covariates vary per interval, and a `TimeVaryingCox` that consumes it. The upgrade is
encoded `0` before it happens and `1` after, so it cannot leak future survival.

```python
result = tenure.naive_vs_corrected_immortal_demo()    # the upgrade truly has no effect (HR = 1)
print(f"naive (static ever-upgraded) HR: {result['naive_hazard_ratio']:.3f}")   # ~0.62, illusory
print(f"corrected (time-varying)     HR: {result['corrected_hazard_ratio']:.3f}")  # ~1.02, truth
# naive audit warns TNR004; the interval-design audit passes it (the bias cannot occur).
```

Build an interval design and fit the time-varying Cox:

```python
study = tenure.StudyDesign.from_intervals(
    panel, id_col="customer_id", origin_col="signup_date",
    interval_start_col="period_start", interval_end_col="period_end", event_col="churned",
    covariate_cols=["plan", "monthly_usage", "promo_active"],   # may change each interval
)
tv = tenure.TimeVaryingCox().fit(study)
print(tv.summary)                       # covariate, coef, hazard_ratio, p_value
print(tv.risk_scores().head())          # per-interval, time-varying partial hazard ratio

# Survival for one hypothetical customer's covariate PATH -> a SurvivalFunction the outputs consume:
path = tenure.StudyDesign.from_intervals(one_customer_panel, id_col=..., covariate_cols=[...])
curve = tv.predict_survival(path)
print(tenure.rmst(curve, horizon=365))
```

**Landmarking.** For a static model that still avoids immortal-time, `tenure.landmark(study, L)`
keeps only subjects at risk at tenure `L`, fixes their covariates to the value as of `L`, and
returns a single-interval design (delayed entry at `L`) that `CoxPH` / `KaplanMeier` consume
unchanged.

## Validation (v0.4): prove it generalizes forward in time

A model that fits the past can still fail on the future. v0.4 evaluates predictions the *honest* way
-- out-of-time -- and makes the biased way (a random split that leaks the future) hard to do by
accident. `temporal_holdout` splits at a calendar cutoff: training is censored at the cutoff (no
post-cutoff event can leak in), and the test cohort is the customers still active at the cutoff,
scored on what actually happened *after* it.

```python
train, test = tenure.temporal_holdout(study, cutoff="2024-01-01")
cox = tenure.CoxPH().fit(train)

# Discrimination: do higher-risk customers churn sooner? (0.5 = chance, 1.0 = perfect)
print(tenure.concordance(cox, test).estimate)

# Accuracy + calibration over a horizon: time-dependent IPCW Brier score and its integral (lower
# is better). Times must be a positive, increasing grid; extrapolation past support is reported.
print(tenure.brier(cox, test, [30, 60, 90]).table)
print(tenure.integrated_brier(cox, test, [30, 60, 90]).estimate)

# Reliability: predicted vs Kaplan-Meier-observed survival, by risk bin.
cal = tenure.calibration(cox, test, horizon=90)
print(cal.metadata["calibration_error"])        # support-weighted |predicted - observed|
tenure.plot_calibration(cal)                     # reliability diagram vs the diagonal

# tenure.random_split(study) exists but warns (VAL001): survival validation should be forward-in-time.
```

Every metric returns a `ValidationResult` (`.table` + `.metadata` with the prediction time, model
type, train/test sizes, and any `VAL00x` support warnings) so a validation report travels with its
provenance. (C-index wraps lifelines; the Brier score / IBS are implemented directly to keep the
core dependency-light. Brier/IBS and calibration support `CoxPH` and overall survival curves;
time-varying-Cox accuracy metrics are a later addition.)

## Beyond the data window (v0.5): inference, projection, remedies, error bars

v0.5 rounds out the day-to-day analyst surface -- each piece keeping the same honesty guarantees
as the rest of the library:

```python
df = tenure.load_svod_demo(with_left_truncation=False)
study = tenure.StudyDesign.from_event_dates(
    df, id_col="customer_id", origin_col="signup_date", churn_date_col="churn_date",
    active_as_of="2026-05-31", covariate_cols=["plan", "channel"],
)
tenure.audit(study)

# Are the group curves actually different, or just noise? Left-truncation-aware log-rank:
print(tenure.logrank_test(study, by="plan").summary)

# Principled projection past your data: a fitted distribution is defined at every tenure,
# so 3-year LTV from 1 year of history is a model projection, not a flat-tail readoff.
para = tenure.ParametricSurvival("weibull").fit(study, by="plan")
print(tenure.rmst(para, horizon=1095))                  # truncated=False

# Best of both: empirical KM where you have data, the model's conditional tail beyond --
# spliced continuously, with the data/model boundary recorded and drawn on plots.
km = tenure.KaplanMeier().fit(study, by="plan")
hyb = tenure.hybrid_survival(km, para)

# When the PH test flags a covariate, the remedy is one argument on the same design:
strat = tenure.CoxPH(strata=["plan"]).fit(study)

# What is each CURRENT customer worth over the next year? Conditional on how long they have
# already stayed; the hybrid's parametric tail values even your longest-tenured customers.
value = tenure.residual_ltv(hyb, study, by="plan", period_margin=12.0, horizon=365.0)
print(value.table.head(), value.metadata["total_residual_ltv"])

# Error bars on discrimination: folds never split a customer, and the per-fold C-index
# honors delayed entry. Complements temporal_holdout (which stays the honest headline).
res = tenure.cross_validate(lambda: tenure.CoxPH(), study, k=5)
print(res.metadata["estimate"], "+/-", res.metadata["std"])
```

## Documentation

- **Docs & tutorials:** [mbagalman.github.io/tenure](https://mbagalman.github.io/tenure/)
- **Example gallery:** [mbagalman.github.io/tenure/gallery/](https://mbagalman.github.io/tenure/gallery/)
- **Bias audit catalog:** [mbagalman.github.io/tenure/audit-catalog/](https://mbagalman.github.io/tenure/audit-catalog/)
- **API stability policy:** [mbagalman.github.io/tenure/stability/](https://mbagalman.github.io/tenure/stability/)
- **Changelog:** [mbagalman.github.io/tenure/changelog/](https://mbagalman.github.io/tenure/changelog/)

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

## License

MIT

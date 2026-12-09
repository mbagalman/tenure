# Roadmap

Tenure v0.9 is the 1.0 candidate: the feature set below is shipped and tested, and the API is
the one we intend to freeze. What stands between 0.9 and 1.0 is not more estimators -- it is
closing the gaps a real customer-value project runs into, and hearing from people who use it on
real subscription data.

If one of the items below is the thing blocking you, or you hit something that is not listed,
please [open an issue](https://github.com/mbagalman/tenure/issues). Feedback during 0.9 is what
decides the 1.0 surface.

## Shipped

| Release | Theme | What landed |
|---|---|---|
| v0.1 | Correctness | Study designs from dates or statuses, the bias audit (TNR001-TNR005), Kaplan-Meier with delayed entry, retention / RMST / period-correct LTV, the naive-vs-corrected demo |
| v0.2 | Risk modeling | Cox PH, per-customer churn-risk scores, proportional-hazards diagnostics, Nelson-Aalen |
| v0.3 | Time-varying data | Interval (start-stop) designs, time-varying Cox, immortal-time prevention, landmarking |
| v0.4 | Validation | Out-of-time holdout, C-index, IPCW Brier / IBS, calibration |
| v0.5 | Adoption | Left-truncation-aware log-rank, parametric survival, stratified Cox, hybrid curves, panel-aware cross-validation |
| v0.9 | 1.0 candidate | API freeze review and stability policy, vectorized log-rank, example gallery, PyPI release; 0.9.1 adds per-customer residual LTV and fixes stratified Cox predictions; 0.9.2 adds margin schedules, the resubscriber walkthrough, and "not evaluated" audit results; 0.9.3 adds window-cut detection (TNR006) and fixes Cox prediction on new designs; 0.9.4 fixes Cox survival under delayed entry and six smaller review findings |

The [changelog](changelog.md) has the detail for each release.

## Before 1.0

These are ordered by how much they matter to someone running a customer-value project.

### Value of the customers you already have -- shipped in 0.9.1

Cohort LTV is measured from signup. The question most projects end on is different: what is each
*current* subscriber worth from here, given how long they have already stayed and what we know
about them? [`residual_ltv`](reference/outputs.md) now answers it, per customer, conditional on
current tenure (and covariates, with a Cox model), with the same horizon-support honesty as cohort
LTV. See the [changelog](changelog.md).

### Margins that change over time -- shipped in 0.9.2

Real subscriptions have introductory pricing, plan-specific prices, and price increases. LTV
margins can now be a schedule by period, differ by group, or be set per customer, and a price
change can be scheduled from today. See [the tutorial](tutorials/retention-and-ltv.md#margins-that-change-plan-prices-intro-offers-price-rises).

### Resubscribers -- shipped in 0.9.2

People cancel and come back, and in streaming they do it a lot. The gallery page
[Customers who come back](gallery/customers-who-come-back.md) covers both readings -- what a
subscription is worth and what a customer is worth, comebacks included -- plus the comeback
rate that quietly undercounts. Formal recurrent-event estimators stay after 1.0.

### Evidence on real data

The gallery leans on synthetic data with known truth, which is the only way to *prove* a
correction is right. It needs a companion: a public dataset where the audit catches a real
design problem, start to finish.

### Saying plainly what the audit can and cannot see -- shipped in 0.9.2

Several checks depend on facts only you know -- most importantly, how far back your event
history actually reaches. The audit forces that question; it cannot answer it for you. The
[audit catalog](audit-catalog.md#what-the-audit-sees-and-what-you-must-tell-it) now says which
checks read the data and which need your declaration, and a check that is missing its
declaration is reported *not evaluated* instead of being skipped silently.

### Spotting a window cut from the data -- shipped in 0.9.3

Some window cuts do leave a trace: a long stretch of signups with no recorded churn at all,
then churn appearing abruptly on one date. The new check
[TNR006](audit-catalog.md#tnr006-event-history-gap) flags that pattern as evidence (not proof),
names the date, and says how many churns were expected before it.

### How Tenure relates to other tools -- shipped in 0.9.3

The [Scope](scope.md#which-tool-for-which-problem) page now places Tenure next to lifelines,
scikit-survival, and the customer-lifetime-value libraries (PyMC-Marketing; lifetimes, now
archived), with a note on when PyMC-Marketing's subscription model is the better fit.

### Smaller items

- Uniform `to_markdown` / `to_csv` on every report object.
- More gallery pages: cohort retention with log-rank, Cox with the stratified remedy,
  immortal time, validation end to end.
- Regularization control (`l1_ratio`) on Cox.
- An audit check for churn dates manufactured from an inactivity rule ("90 days idle =
  churned"). Such a rule cannot label anyone in the last 90 days before the snapshot, so recorded
  churn stops short of the data's end -- the mirror image of TNR006, and detectable the same way.

## What makes it 1.0

1.0 ships when the items above that touch the API (remaining value, margin schedules, how
repeat subscriptions enter a design) have landed, and the library has been used on real
subscription data outside its author's hands without turning up a reason to reshape the
surface. From 1.0 the [stability policy](stability.md) is binding.

## After 1.0

Broader survival-analysis coverage, roughly in this order of likelihood: competing risks
(cause-specific hazards, cumulative incidence), discrete-time hazard models for billing-cycle
churn, recurrent-event and multi-state models, production scoring and model persistence, polars
support, exportable HTML/PDF reports and a visual theme system, interactive plots. See
[Scope](scope.md) for where the boundary sits today.

## Not planned

**Models for churn you cannot observe** (BG/NBD, Pareto/NBD and the like, for businesses where
customers simply go quiet). Tenure is for businesses with an official churn event -- a
cancellation, a non-renewal, a closure -- and its value is getting the design of that study
right. Latent-attrition models are well served by
[PyMC-Marketing](scope.md#which-tool-for-which-problem); Tenure points there instead of
duplicating them.

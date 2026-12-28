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
| v0.9 | 1.0 candidate | API freeze review and stability policy, vectorized log-rank, example gallery, PyPI release; 0.9.1 adds per-customer residual LTV and fixes stratified Cox predictions; 0.9.2 adds margin schedules, the resubscriber walkthrough, and "not evaluated" audit results; 0.9.3 adds window-cut detection (TNR006) and fixes Cox prediction on new designs; 0.9.4 fixes Cox survival under delayed entry and six smaller review findings; 0.9.5 adds discrete billing-cycle models (`DiscreteHazard`, upfront vs. pro-rated LTV, `TNR007`, gallery walkthrough) and seven public-benchmark hardening fixes; 0.9.6 adds the T-04 real-data proof gallery page (Spanish motor insurance), `CoxPH.summary`, real-data correctness fixes (`churn_risk_scores`, `TNR004`, `TNR006`, `TNR007`), and 10x--80x vectorization across audits, `DiscreteHazard`, and Cox scoring; 0.9.7 names the scale of every summary confidence bound (`coef_ci_*` plus exponentiated bounds), rejects mismatched time units in forward Cox scoring, and extends `TNR004` to integer-valued float codes |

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

### Evidence on real data -- shipped in 0.9.6

The gallery leans on synthetic data with known truth, which is the only way to *prove* a
correction is right. It now has a real-data companion:
[Real data: Spanish motor insurance](gallery/spanish-motor-insurance.md) (53,502 real contracts,
CC BY 4.0), where `TNR006` catches a genuine 35-year window cut (`2015-11-02`), `TNR007` catches
real annual/semiannual renewal clustering, delayed entry cuts 5-year survivorship bias in half,
and `DiscreteHazard` models the renewal spikes end to end.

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

### Discrete billing-cycle models (with off-cycle churn and upfront vs. pro-rated LTV) -- shipped in 0.9.5

Real subscriptions often bill on fixed, mixed cycles -- monthly, quarterly, semiannual, and
annual -- where churn concentrates on renewal dates, accounts occasionally switch cycles or plans
mid-life, and some accounts cancel off-cycle (for example, calling support mid-cycle with a
pro-rated refund).

The discrete-billing stack is now implemented and ready for real-data pilot testing before 1.0
freezes:

- **Billing-cycle and renewal-anchor metadata** (`billing_cycle_col` + optional `cycle_anchor_col`
  for delayed entrants or re-anchored accounts) on compact single-spell and interval designs using
  real calendar-date renewal rules (month-end clamping, leap days, and one Canonical
  Renewal-Timestamp Rule -- no pre-expanding to one row per month).
- **`DiscreteHazard`**, a pure `numpy`/`scipy` discrete-time hazard estimator (`"cloglog"` and
  `"logit"`) separating point-in-time renewal opportunities from partial-exposure off-cycle
  intervals, feeding `SurvivalFunction`, LTV, `churn_risk_scores` (with explicit
  `horizon_clock="tenure" | "forward"`), and out-of-time validation (`concordance`, `brier`,
  `integrated_brier`, `calibration`) using prediction-time-only cadence information.
- **Payment-schedule-tied upfront vs. pro-rated LTV and `residual_ltv`**
  (`billing_timing="prorated" | "upfront"`), valuing each cadence/schedule profile before
  aggregating (rejecting pooled mixed-cadence curves), excluding already-collected current-cycle
  payments in `residual_ltv`, and discounting fractional time to renewal.
- **Exposure-aware billing-cycle audit check (`TNR007`)** comparing churn against observed renewal
  opportunities (reporting `not evaluated` when schedule alignment cannot be tested or dates are
  heaped), plus the CI-executed gallery walkthroughs
  [Mixed billing cycles & upfront LTV](gallery/billing-cycles.md) and
  [Real data: Spanish motor insurance](gallery/spanish-motor-insurance.md). Real-world billing
  pilot feedback (T-07) remains the open gate before freezing 1.0.

### Smaller items

- Uniform `to_markdown` / `to_csv` on every report object.
- More gallery pages -- done: [cohort retention with log-rank](gallery/is-retention-improving.md),
  [Cox with the stratified remedy](gallery/stratified-cox.md),
  [immortal time](gallery/do-upgraders-stay-longer.md), and
  [validation end to end](gallery/validating-a-churn-model.md).
- Regularization control (`l1_ratio`) on Cox.
- An audit check for churn dates manufactured from an inactivity rule ("90 days idle =
  churned"). Such a rule cannot label anyone in the last 90 days before the snapshot, so recorded
  churn stops short of the data's end -- the mirror image of TNR006, and detectable the same way.

## What makes it 1.0

1.0 ships when the items above that touch the API (remaining value, margin schedules, how
repeat subscriptions enter a design, and discrete billing-cycle models) have landed, and the
library has been used on real subscription data outside its author's hands without turning up a
reason to reshape the surface. From 1.0 the [stability policy](stability.md) is binding.

## After 1.0

Broader survival-analysis coverage, roughly in this order of likelihood:

- **Competing risks** -- cause-specific hazards and Fine-Gray / cumulative incidence (CIF), for
  separating distinct exit causes such as voluntary cancellation vs. involuntary payment-failure
  churn (and plan upgrades/pauses).
- **Recurrent-event and multi-state models** -- formal repeat-event estimators (Andersen-Gill,
  PWP) for resubscribers / win-backs, and multi-state transitions (`active -> paused -> churned`).
- **Platform & reporting** -- production scoring and model persistence, polars support,
  exportable HTML/PDF reports and a visual theme system, interactive plots.

See [Scope](scope.md) for where the boundary sits today.

## Not planned

**Models for churn you cannot observe** (BG/NBD, Pareto/NBD and the like, for businesses where
customers simply go quiet). Tenure is for businesses with an official churn event -- a
cancellation, a non-renewal, a closure -- and its value is getting the design of that study
right. Latent-attrition models are well served by
[PyMC-Marketing](scope.md#which-tool-for-which-problem); Tenure points there instead of
duplicating them.

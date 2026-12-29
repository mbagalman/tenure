# Roadmap

Tenure 0.9 is in beta. The [API stability policy](stability.md) takes effect at 1.0.
If your subscription data exposes a gap, [open an issue](https://github.com/mbagalman/tenure/issues)
describing the business question and a small, anonymized example.

## Available today

- Estimate [retention and lifetime value](tutorials/retention-and-ltv.md), including
  remaining value for active customers and margins that change over time.
- Analyze [repeat subscriptions](gallery/customers-who-come-back.md) and
  [mixed billing cycles](gallery/billing-cycles.md), including upfront payments.
- Check for [study design problems](audit-catalog.md) and
  [validate predictions on later data](tutorials/validation.md).

See the [changelog](changelog.md) for release history and upgrade guidance.

## Toward 1.0

Feedback from real subscription analyses will help shape the final API.
Possible improvements include consistent report exports, more control over Cox
regularization, and a check for churn dates inferred from inactivity. For example,
a 90-day inactivity rule can hide cancellations near the snapshot date.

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

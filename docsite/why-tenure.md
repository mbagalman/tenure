# Why Tenure?

## Who counts as being at risk?

A retention curve depends on who could have churned at each point in time.
For example, if your billing export starts in January, a customer who joined
the previous June may already have seven months of tenure. Using those seven
months as observed churn-free time can inflate estimated retention.

Tenure helps you define the risk set and check it before using estimators
such as Kaplan-Meier and Cox. See [which tool fits your problem](scope.md#which-tool-for-which-problem).

## The biases that hide in business churn data

Four design mistakes recur in real subscription data. Each produces a confident, wrong number.

### Left-truncation / delayed entry

Your event log often does not reach back to every customer's true signup. A billing-system
migration, a data-warehouse cutover, an analytics tool installed last year -- any of these means
older customers were only *observed* starting from some later date. If you treat their full tenure
as observed, you implicitly assume they could have churned during a period you never watched. They
could not, because if they had, they would not be in your data. This **inflates retention and LTV
upward**: the survivors are over-represented.

The fix is delayed entry (left-truncation handling): each such customer enters the risk set at the
tenure they were first observed, not at tenure zero. Notice what makes this bias dangerous: the
missing churns leave no rows. Sometimes their absence still shows -- no churn at all before some
date, while thousands of customers were active -- and Tenure reports that evidence
([TNR006](audit-catalog.md#tnr006-event-history-gap)). A gap can also leave no trace. [TNR001](audit-catalog.md)
asks about customers who signed up before the observation window. If their
earlier cancellations are missing, model delayed entry. If the observation
window itself is unknown, the audit may leave the check unevaluated.
Confirm the coverage dates with whoever manages your billing records.

### Time-origin confusion

The clock for churn survival starts at the customer's **signup**, not at the start of your
observation window. Using the window start as `t = 0` mislabels everyone's tenure and conflates
calendar time with tenure time. Tenure keeps origin, calendar time, and tenure time as distinct
concepts throughout ([TNR002](audit-catalog.md)).

### Event / censoring mislabeling

A customer who *upgraded* and one who *cancelled* are not the same exit. If an upgrade or a
forced migration is silently labeled as "churned," you over-count churn; if it is labeled
"censored" without thought, you assume that exit is independent of churn risk (the
independent-censoring assumption), which is often false and biases the curve. Tenure forces you to
declare the intent of every exit status and warns when a non-churn exit is censored
([TNR003](audit-catalog.md)).

### Immortal-time bias

Classifying customers by a *future-looking* attribute -- "ever upgraded," "ever contacted
support" -- credits the eventual-upgraders with all the person-time *before* they upgraded, during
which they could not yet have the attribute and (often) could not yet have churned. This fabricates
a protective effect out of nothing. Tenure *warns* about the signature in a static design
([TNR004](audit-catalog.md)). In a [time-varying design](tutorials/time-varying.md),
record the attribute as `0` before the event and `1` after it.

## What Tenure adds

Tenure combines survival estimators from [lifelines](https://lifelines.readthedocs.io/)
with a study-design audit, lifetime value calculations, and out-of-time validation.
[`RetentionStudy.run()`](tutorials/your-data.md) audits automatically. When using
estimators directly, call `tenure.audit(study)` before fitting.

Some checks read signatures straight from the data
(origins piled up on the window start, a covariate that only appears late in tenure, statuses
with no declared meaning, a stretch of history with no recorded churn). Others hinge on facts no table contains, such as when event recording
began. For those, the audit's job is to make the question impossible to skip, not to answer it.
The [catalog](audit-catalog.md#what-the-audit-sees-and-what-you-must-tell-it) spells out which
is which.

## What Tenure is not (yet)

Tenure focuses on **contractual subscriptions** such as streaming services, where churn is
observed directly. It is intentionally focused (see [Scope](scope.md) for the full boundary and the
one question that decides whether Tenure fits your problem):

- It does **not** do non-contractual / latent-attrition models (BG/NBD, Pareto/NBD), by design:
  Tenure is for businesses with an official churn event. For customers who just go quiet,
  [PyMC-Marketing](scope.md#which-tool-for-which-problem) is the tool.
- It does **not** include competing-risks or multi-state estimators yet (the data model can
  represent them; the estimators come later).
- It is **DataFrame-pure**: pandas in, you own your I/O. No warehouse connectors.

See the [installation guide](installation.md) to get started, or jump to the
[quickstart](tutorials/quickstart.md).

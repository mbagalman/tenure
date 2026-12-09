# Why Tenure?

## The problem is the study design, not the estimator

Survival analysis has excellent open-source estimators. [`lifelines`](https://lifelines.readthedocs.io/)
and [`scikit-survival`](https://scikit-survival.readthedocs.io/) implement Kaplan-Meier, Cox
proportional hazards, and much more, correctly. If your only problem is "fit a Kaplan-Meier curve
to a clean risk set," those libraries are complete and Tenure has nothing to add. (For how Tenure
sits next to them and next to the customer-lifetime-value libraries, see
[Which tool for which problem](scope.md#which-tool-for-which-problem).)

But in business churn analysis the risk set is almost never clean to begin with, and *building*
it correctly -- the study design -- is the error-prone part those libraries leave entirely to you.
The math is right; the inputs are quietly wrong; the output looks plausible. That is the worst
failure mode, because nothing complains.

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
([TNR006](audit-catalog.md#tnr006-event-history-gap)). But a cut can leave no trace, so detection
is a bonus, not the safeguard. The safeguard ([TNR001](audit-catalog.md)) *forces the question*: tell it when your records begin and it counts the customers who signed up
earlier and asks whether their early churns were recorded. Say no and the biased design will not
run until delayed entry is modeled. Say nothing and the report lists the check as *not
evaluated* rather than passing it. The answer has to come from you -- typically from whoever
knows when the billing system or warehouse started keeping history.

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
([TNR004](audit-catalog.md)) and *structurally prevents* it once you move to a
[time-varying design](tutorials/time-varying.md), where the attribute is encoded `0` before the
event and `1` after.

## What Tenure adds

Tenure is a **hybrid** library by deliberate design (see the project's architecture decisions):

- It **wraps** the mature estimators (`lifelines`) rather than reinventing them. The math is not
  the value.
- It **builds the gap**: explicit study-design semantics, a pluggable bias audit with stable
  public check IDs, period-correct LTV, and out-of-time validation.

The audit is the hero feature. It runs *before* any number is returned, speaks plain language,
blocks the dangerous designs by default, and -- importantly -- stays quiet on a correctly designed
cohort. That last property ("no crying wolf") is a tested guarantee: a clean cohort returns
all-pass, zero warnings.

Be clear about what kind of tool it is. Some checks read signatures straight from the data
(origins piled up on the window start, a covariate that only appears late in tenure, statuses
with no declared meaning, a stretch of history with no recorded churn). Others hinge on facts no table contains, such as when event recording
began. For those, the audit's job is to make the question impossible to skip, not to answer it.
The [catalog](audit-catalog.md#what-the-audit-sees-and-what-you-must-tell-it) spells out which
is which.

## What Tenure is not (yet)

Tenure's beachhead is **contractual subscription businesses** (streaming/SVOD-like), where churn is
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

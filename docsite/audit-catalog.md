# The bias audit

The audit is Tenure's hero feature. You build a [`StudyDesign`](reference/study-design.md), then
call [`audit`](reference/audit.md) on it *before* fitting anything. The audit runs a registry of
checks with **stable, versioned public IDs** and returns a human-readable
[`AuditReport`](reference/audit.md) classifying the design as block / warn / pass -- and listing,
as *not evaluated*, any check that needs a fact you have not declared.

```python
report = tenure.audit(study)          # raises AuditBlockedError on a blocking design (default)
print(report.to_markdown())            # plain-language explanation of every check
```

## How strictness works

By default the three success-criterion biases **block**: a blocking design raises
`AuditBlockedError` and cannot be fit, so a bias cannot slip through silently. You have two
deliberate escape hatches, both explicit:

- **`strictness="warn"`** on the audit call downgrades blocks to warnings. When you bypass a block
  this way, any chart you produce is stamped with a caveat note so the caveat travels into decks
  (`FR-RC-7`).
- **An attestation** on the `StudyDesign` constructor clears a specific check when you *know* the
  design is genuinely fine (for example, a legitimately late covariate is not immortal-time). This
  is how Tenure avoids "crying wolf" without letting you ignore a real problem by accident.

A correctly designed cohort returns **all-pass with zero warnings**. That is a tested guarantee,
not an aspiration.

## What the audit sees and what you must tell it

The audit reads two things: your data, and what you declare on the `StudyDesign`. Some biases
leave a footprint in the data and the audit can find them on its own. Others do not -- the
classic example is churn that happened before your records began, which leaves no rows at all.
Sometimes the *absence* still shows (TNR006 looks for it), but often nothing does. So the audit
never relies on detection for these: its job is to **make the question impossible to skip**,
not to answer it.

| Check | Read from the data | Must come from you |
|---|---|---|
| **TNR001** | How many customers signed up before `analysis_start` | `analysis_start` itself, and whether churns before it were recorded (`includes_pre_entry_churners`, or delayed entry via `event_observed_from` / `entry_col`) |
| **TNR002** | Whether origins pile up exactly on `analysis_start` | `analysis_start`; whether a same-date cohort is genuine (`attest_origin_correct`) |
| **TNR003** | Statuses with no declared meaning; non-churn statuses mapped to `censored` | What each status means (`status_map`); whether censoring is really independent of churn |
| **TNR004** | Covariate levels that only appear late in tenure | Whether a late attribute was fixed at signup (`attest_invariant_covariates`) |
| **TNR005** | Last event time and at-risk counts behind each horizon | Nothing -- fully data-driven |
| **TNR006** | A stretch with no recorded churn while churn was expected | Nothing to run it; when it fires, the explanation (when recording really began) |
| **TNR007** | Churn clustering on renewal multiples vs. observed renewal opportunities (accounting for censoring, delayed entry, and date heaping) | Optional `billing_cycle_col` (and `cycle_anchor_col` when renewal phase differs from origin) to check declared schedule alignment |

### "Not evaluated" is not "pass"

When a check applies to your design but cannot run -- a declaration is missing, or (TNR006) there
is too little recorded churn to test -- it is
reported as **not evaluated** -- in `report.not_evaluated`, in `to_markdown()`, and in the
`audit_verdict` that travels with every output (for example
`clean (no findings); not evaluated: TNR001, TNR002`). Each entry says what would
let it run. It does not block, because the design may well be fine; but it is an open question,
and `report.clean` does not answer it.

The common case is a date-based design built without `analysis_start`. Tenure then cannot tell a
Full Historical Cohort from a Window-Cut study, so TNR001 and TNR002 stay open until you say when
your records begin -- or attest directly that history is complete (`includes_pre_entry_churners=True`)
and origins are true signups (`attest_origin_correct=True`).

## The checks

TNR001-TNR004 and TNR006 are *design-time* checks run by `audit(study)` before any fit.
TNR005 is an *output-time* guard applied during `summarize` / `rmst` / `survival_weighted_ltv` -- it catches
horizons that outrun the data's support at the moment you compute a number.

| Check | Bias | Default |
|---|---|---|
| **TNR001** | Left-truncation / delayed entry | warn (asks); block once declared incomplete |
| **TNR002** | Time-origin / observation-window confusion | block |
| **TNR003** | Event / censoring mislabeling (+ informative censoring) | block / warn |
| **TNR004** | Immortal-time / future-looking covariate | warn |
| **TNR005** | Weak / over-extrapolated horizon | output-time; warn |
| **TNR006** | Event-history gap (window-cut evidence) | warn |

### TNR001 -- Left-truncation / delayed entry

**The question.** Does your event history reach back to every customer's origin? There are two
study types:

- *Full Historical Cohort* -- event history is complete back to every customer's signup. Fine; no
  delayed entry needed.
- *Window-Cut* -- event recording begins at some later date (`event_observed_from`, e.g. a billing
  migration). Older customers were observed late and **must** enter the risk set with delayed entry
  at tenure `event_observed_from - origin`, or retention and LTV are biased upward.

**What it can and cannot see.** The two can look the same in the data: a window cut removes the
early churners, often without a trace (when it does leave one, [TNR006](#tnr006-event-history-gap)
reports it). So this check does not infer the study type from the dates -- a
customer who signed up before `analysis_start` is not evidence of a problem, only of a question.
It uses `analysis_start` to count the customers the question applies to, and your declaration to
answer it:

| What you declared | Result |
|---|---|
| Delayed entry (`event_observed_from` or `entry_col`) | pass |
| `includes_pre_entry_churners=True` (history is complete) | pass |
| `includes_pre_entry_churners=False`, delayed entry not modeled | **block** |
| `analysis_start` with customers before it, completeness unstated | warn -- asks the question |
| No `analysis_start`, nothing declared | **not evaluated** |

**How to clear it.** Find out when your churn records begin -- usually from whoever owns the
billing system or warehouse -- and pass it as `analysis_start`. If older customers' early churns
are missing, pass the same date as `event_observed_from=` so delayed entry is modeled; if they
are present, declare `includes_pre_entry_churners=True`. See the
[gallery walkthrough](gallery/the-ltv-gap.md) for the full escalation.

### TNR002 -- Time-origin confusion

**What it catches.** Using the observation-window start as `t = 0` instead of the customer's true
signup. The footprint is in the data: at least half of all origins sitting exactly on
`analysis_start`. Without `analysis_start` there is nothing to compare against, and the check is
reported **not evaluated**. Origins that were set to some *other* wrong date -- a first recorded
login, say -- leave no such footprint; that one is on you.

**How to clear it.** Set `origin_col` to each customer's true signup (or first paid date). If a
same-date cohort is genuine -- a launch-day cohort, say -- attest with
`attest_origin_correct=True`; the same attestation closes the question when you have no
`analysis_start` to give.

### TNR003 -- Event / censoring mislabeling

**What it catches.** Two things:

1. **(block)** Any exit status not explicitly mapped to an intent. With `from_status`, you supply a
   `status_map` declaring each status as `event`, `censored`, or `exclude`. Unmapped statuses block
   until you decide.
2. **(warn)** A non-churn exit (upgrade, forced migration) mapped to `censored`. This invokes the
   independent-censoring assumption, which is often false here and biases retention pessimistically.

**How to clear it.** Map every status intent. The warning is informational -- heed it or document
why the censoring is independent.

### TNR004 -- Immortal-time / future-looking covariate

**What it catches.** A covariate level that only appears for higher-tenure customers (a data-driven
quantile-shift heuristic on `group_cols` / `covariate_cols`): if `min(tenure | X=1)` sits well
above zero, early churners could not have had `X=1`, which is the signature of immortal-time. The
language is "consistent with" -- it is a heuristic, not a verdict.

**How to clear it.**

- If the attribute is genuinely a late-but-origin-legitimate fact (e.g. an annual plan that can
  only exist after month one), attest with `attest_invariant_covariates=["annual_plan"]`.
- **Better:** move to a [time-varying / interval design](tutorials/time-varying.md). On an interval
  design TNR004 short-circuits to **pass** -- the bias is structurally prevented because the
  attribute is encoded `0` before it occurs and `1` after, so it cannot leak future survival. This
  is prevention, not warning.

This check warns only for single-spell designs.

### TNR005 -- Weak / over-extrapolated horizon

**What it catches.** Reading a retention/RMST/LTV number at a horizon that outruns the data's
support -- past the last event time, or where the at-risk count is too thin. This is an
*output-time* guard, not a design-time check, because it depends on the horizon you ask for.

**How it behaves.** Rather than silently reading a flat Kaplan-Meier tail, RMST and LTV are
**truncated-and-relabeled** to a per-group effective horizon, and the result is flagged
(`truncated=True`, `supported=False`). You always know which numbers are extrapolated.

### TNR006 -- Event-history gap

**What it catches.** The trace a window cut sometimes leaves: no churn recorded before some date,
although plenty of customers were active and, at the churn rates seen afterwards, should have
been churning. Tenure takes the first recorded churn date, estimates the churn hazard by tenure
from what was observed from that date on, and computes how many churns that hazard predicts in
the customer-time observed *before* it. Zero were recorded. If records are complete, the first
churn is just the first event and the expected count is small (it behaves like an Exp(1) draw);
the check warns when the chance of seeing none falls below 0.1%. The finding names the date and
the expected count -- in the [$10 demo](gallery/the-ltv-gap.md), 2024-01-01 and about 532.

**Evidence, not proof.** It never blocks. It cannot see a cut that starts before the first
signups or a gap in the middle of the history, and a quiet TNR006 does not answer TNR001's
question. When every exit in the table falls on one date -- a calendar rebuilt from a snapshot
(tenure plus a churn flag) -- it says so: the data cannot tell a recent-window churn label from
dates that were simply never recorded.

**How to clear it.** Find out when churn recording really began and model delayed entry from
then (`event_observed_from=`); the corrected design passes. An attestation of complete history
(`includes_pre_entry_churners=True`) does **not** silence it -- the warning then says the data
contradicts the declaration (or, on a calendar rebuilt from one snapshot, that the data can
neither confirm nor contradict it), and it stays on the record (and on charts) if you proceed.
With fewer than 10 recorded churns there is nothing to test, and TNR006 reports **not
evaluated**.

### TNR007 -- Billing-cycle clustering & renewal alignment

**What it catches.** Fixed-cycle subscriptions (monthly, quarterly, semiannual, annual) produce
sharp renewal-boundary churn spikes alongside lower off-cycle churn. TNR007 is **exposure-aware**
and **warn-only** (never blocks): it compares observed boundary churn against exact
exposure-weighted expectations over observed `(entry, exit]` calendar intervals (honoring delayed
entry and right censoring) and guards against calendar day-of-month date heaping (such as a CRM
rounding every churn date to the 1st of the month).

- **When `billing_cycle_col` is absent:** warns if churn clusters strongly on periodic monthly
  renewal multiples above smooth continuous expectation, suggesting `billing_cycle_col` +
  `DiscreteHazard` (and `billing_timing="upfront"` when cycles are billed non-refundably upfront).
- **When `billing_cycle_col` is present:** reports the observed renewal-boundary vs. off-cycle
  split across observed renewal opportunities, and warns if churns pile up at a systematic non-zero
  day shift away from the declared renewal dates (Bonferroni-corrected across candidate shifts of
  4–11 days before/after renewal, catching e.g. a 7-day dunning/grace lag or an offset
  `cycle_anchor_col`).
- **When schedule alignment cannot be tested** (fewer than 20 churns, fewer than 15 observed
  renewal opportunities, a single-snapshot exit calendar, or severe calendar day-of-month heaping):
  reports **not evaluated** rather than silently passing or crying wolf.

**How to clear it.** Declare `billing_cycle_col` (and `cycle_anchor_col` if renewal phase differs
from signup origin) on `StudyDesign`; if churn timestamps include a billing/dunning retry lag, pass
`renewal_tolerance` on `DiscreteHazard` or align `cycle_anchor_col`. Smooth continuous-churn
cohorts pass cleanly.

## Related guards

- **Duplicate customer IDs** (win-backs) violate Kaplan-Meier's independence assumption and
  **block by default** (`FR-SD-7`). Pass a per-spell unique key as `id_col`, or choose an explicit
  `dedup_policy` (`"keep-first"` is unbiased; `"keep-most-recent"` warns -- it drops earlier spells,
  a selection bias). Recurrent events are represented by the
  [interval schema](tutorials/time-varying.md).
- **Period-correct LTV** (`FR-BO-3`): LTV reconciles the survival time unit against the margin
  period, so you cannot accidentally multiply daily survival by a monthly margin.

## Adding your own checks

The audit is a pluggable registry: a new check is a new module plus a `@register` decoration, with
no edits to the core. Check IDs are a public contract and are versioned. See the
[audit API reference](reference/audit.md).

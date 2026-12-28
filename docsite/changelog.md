# Changelog

All notable changes to Tenure are recorded here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and the project follows
[Semantic Versioning](https://semver.org/); the [API stability policy](stability.md) takes
effect at v1.0.0.

Audit check IDs (TNR001-TNR007, VAL001-VAL003) are a stable public contract across all releases.

## [Unreleased]

### Documentation

- **Four new gallery walkthroughs** (T-09), each on synthetic data with known truth and executed
  by the test suite: *Is retention really improving?* (cohort comparison and the log-rank test),
  *When one curve shape does not fit every plan* (the proportional-hazards diagnostic and the
  stratified Cox remedy), *Do upgraders really stay longer?* (immortal-time bias, `TNR004`,
  time-varying Cox and landmarking), and *Is the model good enough to act on?* (out-of-time
  validation end to end).

## [0.9.7] -- 2026-12-27

Summary-table and scoring polish from review of 0.9.6. **Note the column rename on
`CoxPH.summary` and `DiscreteHazard.summary` below** -- code reading `ci_lower` / `ci_upper` must
switch to `coef_ci_lower` / `coef_ci_upper`.

### Changed

- **Explicit CI scales on `CoxPH.summary` and `DiscreteHazard.summary`:** Renamed `ci_lower` /
  `ci_upper` to `coef_ci_lower` / `coef_ci_upper` and added exponentiated confidence bounds
  (`hazard_ratio_ci_lower` / `hazard_ratio_ci_upper` on `CoxPH.summary`; `exp_coef_ci_lower` /
  `exp_coef_ci_upper` on `DiscreteHazard.summary`, where `exp_coef` is a hazard ratio under
  `cloglog` and an odds ratio under `logit`) so coefficient-scale bounds can no longer be misread
  against ratio estimates.

### Fixed

- **Exact exponentiation on extreme `DiscreteHazard.summary` coefficients and CIs:** Removed the
  `[-500, 500]` pre-clipping on `exp_coef`, `exp_coef_ci_lower`, and `exp_coef_ci_upper` (under
  `np.errstate(over="ignore", under="ignore")`), so extreme penalized estimates and Wald bounds
  report true `exp(x)` (including `0.0` / `inf` on underflow/overflow) and preserve
  `exp_coef_ci_lower <= exp_coef <= exp_coef_ci_upper`.
- **`CoxPH` forward scoring rejects mismatched `time_unit`:** `churn_risk_scores(cox, design, ..., horizon_clock="forward")`
  now raises `TenureValidationError` when `design.time_unit != cox.design.time_unit` instead of
  silently adding current tenures and horizons on different clocks.

- **Model-specific `TNR005` past-support scoring warning:** `churn_risk_scores(..., horizon_clock="forward")`
  now reports accurately for `CoxPH` that `forward survival_at_horizon is NaN` while `risk_score`
  remains the time-invariant partial hazard (instead of mentioning `DiscreteHazard` `risk_score`).
- **`TNR004` now checks low-cardinality integer-valued float codes** (such as nullable `0.0`/`1.0`/
  `NaN` indicators or float-coded plan factors with `<= 20` distinct integer values), while still
  skipping fractional floats (e.g. repeated prices like `499.99`) and high-cardinality numeric
  covariates.

## [0.9.6] -- 2026-12-10

Real-data hardening, scaling, and the T-04 real-data proof page from stress-testing Tenure against
three large authentic portfolios: Spanish Motor Vehicle Insurance (53,502 contracts / 38-year span,
CC BY 4.0), UK Home Insurance (189,021 policies / single-snapshot status table), and KKBox
`transactions_v2` (897,854 users across 4 billing cadences + cadence switchers). **See the re-run
advisory under Fixed** if you used `churn_risk_scores(..., horizon_clock="forward")` past model
tenure support or `TNR007` with an in-window `cycle_anchor_col`.

### Added

- **Real-data proof gallery page (T-04):** [Real data: Spanish motor insurance](gallery/spanish-motor-insurance.md)
  demonstrating `TNR006` catching a genuine 35-year window cut (`2015-11-02`), `TNR007` catching
  real annual/semiannual renewal clustering (93.0% aligned across 104,738 renewal opportunities),
  >2x 5-year survivorship bias corrected via delayed entry, `DiscreteHazard` (85.8x renewal hazard
  spike), upfront vs. pro-rated LTV, and out-of-time validation against stratified Cox.
- **Backend-neutral `CoxPH.summary` property**, returning a tidy DataFrame
  (`covariate`, `coef`, `hazard_ratio`, `se`, `z`, `p_value`, `ci_lower`, `ci_upper`) matching
  `TimeVaryingCox.summary` and `DiscreteHazard.summary` without leaking lifelines internals.

### Changed

- **Vectorized Gregorian calendar arithmetic & 10x--80x real-data speedups** across audits,
  `DiscreteHazard`, and `CoxPH` scoring (preserving exact calendar month-end clamping and leap-day
  parity):
  - `TNR007`: exact `O(1)`-per-subject disjoint boundary-window overlap and vectorized renewal
    bracketing (`60.8s -> 0.78s` on 53.5k 38-year contracts; `6.9s` full audit on 898k KKBox users).
  - `expand_person_period` & `DiscreteHazard`: vectorized NumPy person-period expansion,
    block-structured CSR-period `_DesignMatrix` for `baseline="period"` (eliminating dense
    `N x P` allocation and unused SVD when `penalizer > 0`; 53.5k 38-year 468-term fit dropped
    from >8 min to `25.9s`), and hoisted/cached `predict_survival` (4x--8x faster scoring and
    validation).
  - `CoxPH` scoring (`survival_at_step` / `forward_survival_at_step`): evaluates
    `exp(-H0_stratum(t) * partial_hazard)` directly per stratum instead of materializing full
    `(n_times x chunk)` survival matrices (`26.7s / 38.4s -> 0.73s / 0.72s` on 185k UK policies,
    matching `predict_survival_aligned` to `1e-12`).
- **Clearer delayed-entry boundary & window-cut errors:** `StudyDesign` now distinguishes
  zero-follow-up snapshot-day signups (`entry == exit == 0`, e.g. `origin == active_as_of`) from
  genuinely pre-entry churners (`entry > exit` or `entry > 0` with `entry == exit`), and `TNR006`
  remediation notes using the day prior to `first_churn_date` when churns occur on that boundary.

### Fixed

**Re-run advisory:** `churn_risk_scores(..., horizon_clock="forward")` for customers whose current
tenure is already at or past model tenure support, and `TNR007` renewal-alignment counts when
`cycle_anchor_col` is a renewal date inside the observation window, change in this release -- see
the first two items.

- **`churn_risk_scores(..., horizon_clock="forward")` silently returned `risk_score = 0.0` (and
  `survival_at_horizon = 1.0`) for customers already past model tenure support.** Both
  `DiscreteHazard` and `CoxPH` now return `NaN` for `survival_at_horizon` (and `DiscreteHazard`
  `risk_score` / `risk_percentile`) when `t0 >= support_end`, emit a `TNR005` warning whenever
  scoring reaches or crosses model support, and record `n_past_support` / `n_beyond_support` in
  `RiskScores.metadata`.
- **`TNR007` silently dropped `k <= 0` renewals when `cycle_anchor_col` fell inside the observation
  window** (e.g. passing `Date_last_renewal` as the anchor). `_nearest_renewal_offset_days` and the
  vectorized offset helper no longer enforce `k_prev >= 1`, restoring exact alignment (e.g.
  `67.8% -> 93.0%` on the Spanish insurance portfolio).
- **`TNR004` false-positived on continuous float / high-cardinality numeric `covariate_cols`**
  (e.g. `Premium`, `driver_age`) via an `O(N * U)` loop, did not scale its 30-day gap threshold
  by `time_unit`, and still carried stale `"v0.3"` remediation wording. Continuous/high-cardinality
  numeric covariates are now skipped, level aggregation is vectorized via `groupby`, `_DELTA_DAYS`
  scales with `design.time_unit`, and remediation points to `from_intervals` / `landmark`.
- **`TNR006` `single_exit_date` now checks recorded churns (`event == 1`)** rather than all rows,
  aligning with `TNR007` so interval designs and early-censored tables whose churns all land on a
  single snapshot date are properly diagnosed as a single-date churn artifact.

## [0.9.5] -- 2026-12-10

Discrete billing-cycle models beta (T-18 through T-24) plus seven hardening fixes from public-dataset
validation (T-17). **Audits now include `TNR007` (warn-only)**; **see the re-run advisory under
Fixed** if you used `from_status` with post-snapshot `"exclude"` rows, or IPCW Brier/IBS on
datasets with churns tied with censoring times.

### Added

- **Billing-cycle and renewal-anchor metadata on `StudyDesign` (T-18).** Optional
  `billing_cycle_col` (`monthly`, `quarterly`, `semiannual`, `annual`, or custom `cycle_lengths`)
  and optional explicit `cycle_anchor_col` (for delayed entrants or same-cadence re-anchors) on
  `from_event_dates`, `from_status`, and `from_intervals`. Uses real calendar-date renewal
  arithmetic (month-end clamping and leap days) and propagates cycle and anchor metadata through
  `temporal_holdout`, `landmark`, and `panel_folds`.
- **`DiscreteHazard` estimator (T-19, T-20).** Pure `numpy`/`scipy` Newton-IRLS discrete-time
  hazard model (`link="cloglog"` or `"logit"`, zero new dependencies) expanding compact
  `StudyDesign` inputs internally into point-in-time renewal opportunities
  (`is_renewal_period=1`) and partial-exposure off-cycle intervals (`is_renewal_period=0`, exact
  interval-splitting invariance under both links). Enforces explicit rank-deficiency, separation,
  and unsupported-cadence-renewal guards (raising clearly when `penalizer=0` or stabilizing under
  L2 ridge when `penalizer > 0`). Exposes `.summary`, `.predict_hazard()`, `.profile_grid()`,
  and `.predict_survival(..., future_schedule=...) -> SurvivalFunction` with per-cadence
  `support_end` honoring TNR005.
- **Payment-schedule-tied upfront vs. pro-rated LTV & `residual_ltv` (T-21).** Additive
  `billing_timing="prorated" | "upfront"` on `survival_weighted_ltv`, `residual_ltv`, and
  `summarize`, plus `"quarter"`, `"semiannual"`, and `"year"` margin periods and first-class
  `DiscreteHazard` support in `residual_ltv`. `"prorated"` (default) is bit-identical to prior
  releases. `"upfront"` ties cash flows to each profile/customer's actual payment schedule
  (refusing pooled mixed-cadence curves), uses post-jump right-continuous `S(r)`, excludes
  already-collected `r <= active_as_of` in `residual_ltv`, applies `r < horizon`, discounts
  fractional time to renewal, and records `payment_schedule_source` in report metadata.
- **TNR007 -- billing-cycle clustering & renewal alignment (T-22).** Registered, warn-only,
  exposure-aware audit check comparing boundary churn against exact observed exposure and renewal
  opportunities (guarding against censoring, delayed entry, single-snapshot calendars, and CRM
  day-of-month date heaping). Warns on undeclared periodic renewal clustering or declared
  systematic schedule shifts (Bonferroni-corrected across 4--11 day shifts), reports
  `NOT_EVALUATED` when schedule alignment cannot be tested, and preserves the clean-cohort
  invariant on smooth continuous churn.
- **Scoring and out-of-time validation for `DiscreteHazard` (T-23).** Wired `DiscreteHazard` into
  `churn_risk_scores` (adding explicit `horizon_clock="tenure" | "forward"` and opt-in
  `future_schedule`, with terminal-row dedup parity for both `DiscreteHazard` and `CoxPH` on
  interval designs), `concordance` (explicit eval-clock `horizon=...`), `brier`,
  `integrated_brier`, and `calibration`, strictly using prediction-time-only `TestCohort.table`
  information.
- **Gallery walkthrough (T-24).** New CI-executed example
  [Mixed billing cycles & upfront LTV](gallery/billing-cycles.md).

### Fixed

**Re-run advisory:** results from `from_status` when customers had a post-snapshot status mapped
to `"exclude"`, and IPCW `brier` / `integrated_brier` scores when churn events were tied with
censoring times, change in this release -- see the first two items.

- **`from_status` could drop historically at-risk customers using a post-snapshot `"exclude"`
  status.** Status mapping ran before as-of snapshot censoring, so a customer whose exit happened
  *after* `active_as_of` with a status mapped to `"exclude"` (e.g. a future upgrade) disappeared
  from the historical risk set. Snapshot censoring (`exit_date > active_as_of`) now runs first,
  setting post-snapshot rows to right-censored `"active"` before applying `status_map`.
- **IPCW `brier` and `integrated_brier` misweighted churns tied with censoring times.** Under the
  standard event-before-censoring tie convention (Kvamme & Borgan 2023), events tied at time `u`
  precede censoring at `u` and are excluded from the censoring risk set at `u`, with event weights
  using left-limit `G(T_i-)`. `_censoring_km` and `_ipcw_brier_scores` now enforce this tie rule
  consistently.
- **`from_intervals` now validates raw `event_col` values before integer conversion**, rejecting
  fractional floats (e.g. `0.9`, `1.9`) and nulls instead of silently truncating them to `0`/`1`.
- **`CoxPH.fit` now handles same-day churns (`exit_tenure == 0`)** when no delayed entry is
  present, `_breslow_increments` handles `entry <= 0` at `t = 0`, and `correct_baseline_for_entry`
  no longer touches private lifelines `_compute_*` helpers.
- **`ParametricSurvival.fit` raises a clear `TenureValidationError` on `exit_tenure == 0`**
  (breaking down censored-at-0 vs. same-day churns), and **`KaplanMeier` wraps lifelines
  `StatError`** on early delayed-entry risk-set collapse as `TenureValidationError`.
- **`DiscreteHazard` Newton-IRLS quadratic-regime ULP safeguard (`307b342`).** On large
  person-period tables where a near-optimal Newton step's objective improvement falls within
  float64 OpenBLAS summation rounding, Armijo backtracking could reject the full step and stall
  before convergence; the solver now accepts full quadratic-regime steps that halve the gradient
  norm within `64 * eps` of the current objective and scales the gradient stopping tolerance with
  row count.

## [0.9.4] -- 2026-12-08

A correctness release from an external review: seven fixes, two of which change numbers --
**see the re-run advisory under Fixed** if you use `CoxPH` with delayed entry, or Brier /
calibration on parametric or hybrid curves.

### Changed

- **Scope: official churn only.** Models for customers who simply go quiet (BG/NBD, Pareto/NBD)
  are no longer on the roadmap -- [PyMC-Marketing](scope.md#which-tool-for-which-problem) covers
  them. Scope, Why Tenure and the [roadmap](roadmap.md#not-planned) now say so; an audit check for
  churn dates manufactured from an inactivity rule is listed as a candidate instead.
- **`from_status` censors an exit after `active_as_of` at the snapshot**, as `from_event_dates`
  always has. Such a row was kept as an observed churn, letting a future outcome into the fit.

### Fixed

**Re-run advisory:** results from `CoxPH` on a design with **delayed entry** (an `entry_col` or
`event_observed_from`), and Brier/calibration scores for `ParametricSurvival` or
`hybrid_survival` curves, change in this release -- see the first two items.

- **Cox survival under delayed entry used the wrong risk set.** lifelines uses the entry times
  when it fits the coefficients, but builds the baseline hazard as if every customer were at risk
  from tenure 0 -- including customers not yet observed. The baseline came out too small, so
  absolute survival was overstated: `CoxPH.predict_survival`, the `survival_at_horizon` column of
  `churn_risk_scores`, `residual_ltv` with a Cox model, and Brier/calibration of a Cox model.
  Tenure now recomputes the baseline on the correct risk set (subjects who have entered and not
  yet exited), per stratum. Coefficients, hazard ratios, risk ranks and the C-index were never
  affected, nor were designs without delayed entry (all versions up to 0.9.3).
- **Brier and calibration scored a parametric or hybrid curve's plotting grid**, not the fitted
  curve, holding the last grid value flat past the training data -- exactly where those models
  are meant to project. They now evaluate the curve itself, and report extrapolation using the
  curve's own horizon rule (none for a parametric model). Kaplan-Meier and Cox scores are
  unchanged; for Kaplan-Meier, `pct_extrapolated` now counts from the last observed churn rather
  than the last observation, so it can read slightly higher.
- **`TimeVaryingCox.predict_survival(path)` claimed support past the path's end.** Retention
  beyond the path's last stop came back `supported=True` and RMST/LTV integrated the flat
  remainder untruncated. The curve's supported horizon now ends at the path's last stop.
- **Catching `AuditBlockedError` no longer lets you fit the design anyway.** A strict audit that
  blocks now marks the design unfittable for every estimator, `temporal_holdout` and `landmark`.
  Re-running `audit(design, strictness="warn")` is the explicit override.
- **A blank date in an explicit entry column now raises.** It became a missing entry tenure that
  passed TNR001 and reached the estimators.
- **`temporal_holdout` no longer fails on a same-day churn** (signup and churn on one day). The
  training design for a single-spell study is now built from the original rows rather than
  rebuilt as intervals, which also keeps tenures exact.

## [0.9.3] -- 2026-12-08

A correctness release: Cox prediction on a new design, plus a new audit check that can spot a
window cut in the data itself.

**Audits may now return a new warning (TNR006)** on designs that used to audit clean -- see below.
**If you scored or valued a design other than the one a Cox model was fitted on, see the re-run
advisory under Fixed.**

### Fixed

- **Prediction on a new design used that design's category levels, not the model's.**
  `CoxPH.encode_for_prediction` -- and through it `churn_risk_scores(cox, other_design)` and
  `residual_ltv(cox, other_design)` -- and `TimeVaryingCox.encode_for_prediction`,
  `risk_scores(other_design)` and `predict_survival(path)` one-hot encoded categorical
  covariates with the *new* design's levels. If that design lacked the training baseline level
  (say, scoring only premium and standard customers), or held a level never seen in training,
  customers were silently scored as the wrong level or as the baseline. Hardest hit:
  `TimeVaryingCox.predict_survival(path)` for a path holding a categorical covariate at a
  non-baseline level, which was always computed as if at the baseline. Prediction now always
  uses the fitted model's levels; an unseen level (or stratum) raises, as does a design missing
  a covariate. Scoring the training design itself, and numeric covariates, were never affected.
  **Re-run advisory:** re-run any of the calls above made on a design other than the training
  design with categorical covariates, and any `TimeVaryingCox.predict_survival(path)` with a
  categorical covariate (all versions up to 0.9.2).
- `residual_ltv` with a `CoxPH` now rejects a design whose `time_unit` differs from the model's
  (it mixed months and days silently), and an unfitted `CoxPH` gets a clear "fit first" error.
- `churn_risk_scores` rejects a non-finite or non-positive `horizon` (a NaN read the end of the
  curve); `survival_weighted_ltv` validates `horizon` and `discount_rate` like `residual_ltv`
  (`discount_rate=-1` raised `ZeroDivisionError`).
- `dedup_policy="keep-first"` silently dropped a duplicated customer's row with a null origin;
  it now raises, as every other null origin does.
- TNR006, refined before release (after review): too few churns to test is now *not evaluated*, not a pass; on a calendar
  rebuilt from one snapshot it no longer claims to contradict `includes_pre_entry_churners=True`;
  same-day cancellations now count toward the hazard.

### Added

- **TNR006 -- event-history gap** (T-15). A new design-time check that looks for the trace a
  window cut sometimes leaves in the data: no churn recorded before some date while customers
  were active and, at the churn rates seen afterwards, should have been churning. It estimates
  the hazard by tenure from what was observed on or after the first recorded churn and reports
  how many churns that predicts earlier; under complete records this count behaves like an
  Exp(1) draw, so the check warns when the chance of seeing none is below 0.1%. Warns, never
  blocks; names the date and the expected count (the $10 demo: 2024-01-01, about 532). An
  attestation of complete history does not silence it -- the warning then says the data
  contradicts the declaration. When every exit falls on one date (a calendar rebuilt from a
  snapshot), it says the data cannot tell a recent-window label from dates never recorded.
  Modeling delayed entry from the real cut clears it. The statistic is available as
  `tenure.audit.checks.tnr006_event_history_gap.expected_churns_before_first`.

### Changed

- **`churn_risk_scores` reads `survival_at_horizon` off the step curve** (T-13). It previously
  asked lifelines for `times=[horizon]`, which interpolates the baseline linearly between event
  times; every other Tenure output (`retention_at`, `CoxPH.predict_survival`, RMST, LTV,
  `residual_ltv`, validation) reads the right-continuous step curve. Now all agree: a customer's
  `survival_at_horizon` equals `retention_at` on their own `predict_survival` curve. Values
  change slightly (typically well under 1%) whenever the horizon falls between event times;
  `risk_score` and `risk_percentile` are unchanged.
- **Docs: which tool for which problem** (T-06). The [Scope](scope.md#which-tool-for-which-problem)
  page compares Tenure with lifelines, scikit-survival, PyMC-Marketing's CLV module and lifetimes
  (archived in 2024), including when PyMC-Marketing's shifted-beta-geometric subscription model
  fits better. Why Tenure no longer lists lifetimes among the Kaplan-Meier / Cox libraries -- it
  never was one.
- The [Telco gallery page](gallery/telco-churn.md) now shows both readings of its churn label:
  the "last month" reading passes the audit but gives impossible retention, and the standard
  reading proceeds with TNR006 on the record (its chart now carries the caveat stamp).
## [0.9.2] -- 2026-12-08

Margin schedules, a resubscriber walkthrough, and an audit that says what it could not check.
**If you rely on `audit()` coming back silent:** a design without `analysis_start` now lists
TNR001 / TNR002 as *not evaluated*, and TNR001 can now block a design that declares
`includes_pre_entry_churners=False` without modeling delayed entry (see Changed).

### Added

- **Margins that change** (T-02). `period_margin` in `survival_weighted_ltv`, `residual_ltv` and
  `summarize` now also accepts a schedule (a list: the margin in each period, the last value
  continuing -- intro offers, loyalty pricing), a mapping of curve group to number or schedule
  (plan prices), and, for `residual_ltv`, a `Series` indexed by customer id (each customer's own
  price; also how plan prices work with a Cox model). `residual_ltv(margin_clock="forward")`
  counts a schedule from today instead of from signup, for planned price changes. A plain number
  gives bit-identical results to before. `SummaryReport.metadata` and `ResidualLTV.metadata`
  record the margin specification (`period_margin`, plus `margin_clock` for residual LTV).
- **Gallery: [Customers who come back](gallery/customers-who-come-back.md)** (T-03). Resubscribers,
  end to end on synthetic data with known truth: why repeated customer ids are refused,
  subscription-level curves split into first vs returning subscriptions, time-to-return as a
  censored survival question (the naive comeback rate undercounts), and customer value with
  win-backs included -- first subscription only misses a quarter of it, a pooled curve over a
  third.
- **"Not evaluated" audit results** (T-05). A check that applies to the design but needs a
  declaration you have not made is now reported instead of silently skipped: new status
  `Status.NOT_EVALUATED`, collected in `AuditReport.not_evaluated` (separate from `results`, so
  `clean`, `ok`, `passes`, `warnings` and `blocks` are unchanged), shown in `to_markdown()`, and
  appended to the `audit_verdict` metadata of every output, e.g.
  `clean (no findings); not evaluated: TNR001, TNR002`. Not evaluated never blocks.

### Changed

- **The audit no longer goes quiet when `analysis_start` is missing** (T-05). A date-based design
  without it used to audit as clean with TNR001 and TNR002 simply absent -- including the
  left-truncated demo that overstates LTV by $10 a customer. Both are now reported not evaluated,
  with what to declare. TNR001 also now **blocks** when you declare
  `includes_pre_entry_churners=False` without modeling delayed entry and give no
  `analysis_start` (it previously returned nothing), and passes on
  `includes_pre_entry_churners=True`; TNR002 passes on `attest_origin_correct=True`. Interval
  designs report TNR002 not evaluated (they carry no window date).
- **Docs say plainly what the audit can and cannot see** (T-05). Whether event history reaches
  back to signup is not in the data -- unrecorded churns leave no rows -- so TNR001 forces the
  question rather than detecting the answer. The [audit catalog](audit-catalog.md) gains a "what
  the audit sees and what you must tell it" table; Why Tenure and the README no longer say the
  audit detects window cuts.
- `dedup_policy="keep-first"` / `"keep-most-recent"` now choose each id's earliest / latest row
  **by origin date**, as their names say. They previously kept the first / last row in input
  order, so unsorted data could keep an arbitrary subscription. Results change only for input
  that was not already sorted by origin within each id.

## [0.9.1] -- 2026-12-07

A correctness patch for stratified Cox models, plus the first of the pre-1.0 roadmap features.
**If you use `CoxPH(strata=...)`, see the re-run advisory under Fixed.**

### Added

- **`residual_ltv`** -- what each *current* customer is worth from here on. Values every customer
  still active at the snapshot over a forward window, from their own current tenure, using the
  conditional survival `S(t0 + u) / S(t0)`: someone who has already stayed two years is not
  valued on the curve of a new signup. Period-correct and discounted from today; equal to
  `survival_weighted_ltv` for a customer at tenure 0. Works per customer with `CoxPH`
  (stratified included) and per group with `KaplanMeier`, `ParametricSurvival`, hybrid curves, or
  any `SurvivalFunction`. Follows the same support rules as cohort LTV: a window past the curve's
  supported tenure is truncated and flagged, a customer already beyond it gets `NaN` (never a
  made-up number), and both raise a TNR005 warning; a parametric or hybrid tail values every
  customer over the full window. Returns a `ResidualLTV` report (`.table` + `.metadata`, with
  `to_csv`).
- `StudyDesign.active_as_of`: the snapshot date is now kept on designs built by
  `from_event_dates` and `from_status` (and carried into cross-validation folds), so customers
  censored at the snapshot can be told apart from earlier non-churn exits.

### Fixed

- **Stratified Cox predictions paired with the wrong rows.** For a stratified fit
  (`CoxPH(strata=[...])`) lifelines returns survival predictions grouped by stratum rather than
  in input order, and Tenure read them by position. Affected since v0.5.0:
    - `churn_risk_scores`: `survival_at_horizon` was assigned to the wrong customers
      (`risk_score` and `risk_percentile` were correct).
    - `CoxPH.predict_survival` with several profiles whose strata were not already in sorted
      order: curves were attached to the wrong profile labels. (`profile_grid` on the stratified
      column happens to be in sorted order and was unaffected.)
    - `brier`, `integrated_brier` and `calibration` raised `KeyError` on a stratified model; they
      now support it.

  **Re-run advisory:** re-run any `survival_at_horizon` or multi-profile `predict_survival` result
  from a stratified Cox model produced with v0.5.0 through v0.9.0. Unstratified models are
  unaffected.

## [0.9.0] -- 2026-12-07

First public release on PyPI, and the 1.0 candidate. Publishes the intended-to-freeze API and
its [stability and deprecation policy](stability.md) (in force from 1.0, after real-world
feedback -- see the [roadmap](roadmap.md)), the vectorized log-rank pass, the CI-executed
example gallery, and full PyPI + GitHub Pages release packaging.

### Changed

- API freeze review (pre-1.0 renames; no external users affected):
  `hybrid_survival(horizon=...)` is now `plot_horizon=...` (it only controls how far the stored
  plotting arrays materialize -- queries were always exact at any tenure), and
  `naive_vs_corrected_immortal_demo(landmark=...)` is now `landmark_time=...` (the old name
  shadowed the public `landmark()` function).

### Changed (performance)

- `logrank_test` is vectorized to O((rows + events) log rows) -- ~1300x faster on large cohorts
  with continuous tenures (66s -> 0.05s at 100k rows; 0.7s at 1e6). Identical math: per-group
  risk sets via `searchsorted` on sorted entry/duration arrays, deaths via `np.add.at`,
  covariance via einsum; pinned by the lifelines reference-match suite plus a new tie-heavy
  reference case. Degrees-of-freedom rank detection now uses a magnitude-scaled tolerance
  (analytic cancellations leave float residuals the machine-epsilon default miscounts).
- Performance-pass verdicts for the other documented candidates (benchmarked, left as-is):
  the entry-aware CV concordance runs at fold sizes (~1s at 10k rows) where it does not bind;
  one-hot encoding at 1e6 rows x cardinality 50 is a one-time ~6s/400MB cost dwarfed by the
  model fit. Core KM + LTV: 1e6 rows in ~6-8s.

### Added

- **API stability and deprecation policy** ([stability page](stability.md)): the contract that
  takes effect at v1.0.0 -- names, signatures, tidy-frame columns, check IDs, exception types, defaults
  policy, the additive-only metadata guarantee, the explicit escape hatches (`.fitter`,
  constructors, `TestCohort.paths`), and the warn-one-minor-release deprecation procedure.
- `GroupCurve`, `HazardCurve`, and `ParametricGroupCurve` are exported at top level -- matching
  `HybridGroupCurve` and the objects returned by `SurvivalFunction.curve()` /
  `CumulativeHazardFunction.curve()`.
- **Example gallery** (`docsite/gallery/`): complete, narrated analyses whose code blocks are
  executed by the test suite on every commit (doc-rot gate). Launch set: *The $10 mistake*
  (left truncation with the full warn -> attest -> block -> fix audit escalation, checked
  against known truth), *A 3-year LTV from 2 years of data* (KM truncation vs parametric and
  hybrid projection, landing within ~1.5% of truth), and *Real data: Telco churn* (the IBM
  dataset ingested with its assumptions stated out loud -- the tenure-to-dates recipe, the
  survivorship attestation, and the classic contract-type results). Gallery images regenerate
  deterministically via `scripts/build_gallery_images.py`; the Telco CSV is user-downloaded,
  never vendored.
- Release & documentation automation: GitHub Actions workflows for MkDocs GitHub Pages deployment
  and tag-triggered PyPI publishing (Trusted Publishing), wheel/sdist build checks in CI, PyPI
  project URLs, `CONTRIBUTING.md`, and `SECURITY.md`.

### Fixed

- NumPy 2.5 compatibility: switched internal timedelta construction to `pd.to_timedelta(..., unit="D")`
  so the suite runs warning-free on NumPy 2.5+.
- Quickstart wording: omitting `event_observed_from` makes TNR001 **warn and ask** whether
  event history is complete; the block fires when you answer `includes_pre_entry_churners=False`.
  The tutorial previously claimed the omission alone would raise `AuditBlockedError`.

## [0.5.1] -- 2026-07-11

The hardening patch: every finding from four rounds of external review of the v0.5 surface, all
verified empirically before fixing. Two corrections change reported statistics (the stratified
C-index and the log-rank degrees of freedom) -- if you scored stratified models or ran log-rank
tests with sparse groups on v0.5.0, re-run them.

### Fixed

- `retention_at` (and `summarize`) no longer crash on duplicate horizons like ``[30, 30]``
  (review) -- horizons dedupe order-preserving; asking for a horizon twice means asking once.
- `churn_risk_scores` on a `TimeVaryingCox` now raises a clear error pointing at
  `TimeVaryingCox.risk_scores()` / `predict_survival(path)` (review) -- it previously crashed
  with a raw `AttributeError` deep in lifelines (a time-varying fitter cannot produce the
  per-subject survival-at-horizon column from a single covariate row).

- `summarize(horizons=[])` no longer returns an empty table (review): the retention-first inner
  merge annihilated the RMST/LTV rows against an empty retention frame. The table now assembles
  on a base frame of the groups, so an empty-horizons report carries RMST/LTV with no retention
  columns.
- `summarize(horizons="30")` now means a single 30-unit horizon (review) -- the scalar string
  previously iterated to characters and silently produced 3-unit and 0-unit retention. Scalars
  coerce the same way `retention_at` already coerced them.
- `plot_survival` on a user-supplied `ax` anchors the caveat stamp and the hybrid splice note to
  that axes (review) -- they were written with `fig.text` at the corners of the whole figure,
  spraying text across unrelated subplots in a user's grid. Self-managed figures are unchanged.

- `logrank_test` degrees of freedom are now the covariance matrix's actual rank, not a hardcoded
  ``n_groups - 1`` (review): a group never at risk at any event time (all censored before the
  first event) contributes zero variance, and testing the lower-rank statistic against the larger
  df inflated the p-value (overly conservative). A zero-rank covariance (no two groups ever at
  risk together) now raises with guidance. Per-group risk-set counting also switched to a single
  `np.bincount` pass per event time (was an O(rows x groups) mask loop).
- `hybrid_survival` now rejects splicing curves with different ``time_unit``s (review) -- a daily
  empirical curve with a monthly model tail previously spliced silently and misaligned every
  tenure.
- `ParametricSurvival` queries at ``NaN`` tenures now propagate ``NaN`` (review) -- ``NaN > 0``
  is ``False``, so they previously coerced to a silent S = 1.0.

- Stratified Cox models are now scored with the **stratified C-index** (within-stratum pairs,
  pooled by pair count) in both `cross_validate` and `concordance` (review). A stratified model's
  partial hazard carries no baseline, so ranking it across strata assumed the shared baseline the
  model explicitly rejects -- cross-strata pairs are no longer compared, and results record
  `pair_restriction: "within_stratum"`. Note the semantics: the stratified variable's effect lives
  in the baselines and is deliberately not part of the C-index.
- `panel_folds` is now invariant to dataframe row order (review): customer ids are sorted before
  the seeded shuffle, so the same records always produce the same folds.
- Fold designs are built directly from the parent's canonical rows (review): float tenures are
  carried bit-for-bit (no tenure -> date -> tenure round trip) and the parent's covariate
  mappings are inherited, keeping every fold's encoded column space identical.
- The entry-aware concordance documents its O(events x rows) cost (review) -- exact and fine at
  fold sizes, a known bottleneck on very large cohorts.
- `logrank_test` documents the same cost class (review): O(unique event times x rows), which for
  continuous date-derived tenures (every event time unique) degrades to O(events x rows) on very
  large cohorts.

## [0.5.0] -- 2026-07-11

The adoption release: the deferred P2s pulled forward so choosing Tenure over hand-rolled KM + Cox
costs nothing in capability. Group-comparison inference, principled projection past the data
window, the PH-violation remedy, and error bars on validation -- each with the same honesty
guarantees (delayed-entry correctness, no silent extrapolation, leakage asserted) as the rest of
the library. Also the first release with this documentation site.

### Added

- Panel-aware cross-validation (DV4-7, deferred from v0.4): `cross_validate(factory, design, k=5)`
  fits a fresh Cox-family model per fold and returns a per-fold C-index table with mean and spread;
  `panel_folds` partitions by customer id (all of a customer's intervals travel together,
  disjointness asserted); `ensure_panel_safe` is the VAL003 leakage guard for hand-built splits.
  The per-fold C-index is delayed-entry aware -- events are compared only against customers at
  risk at that moment -- and reproduces lifelines' `concordance_index` exactly (tie conventions
  included) when there is no delayed entry. Cross-sectional by design: complements, never
  replaces, `temporal_holdout`.
- `hybrid_survival(km, model)` -- hybrid (spliced) survival curves: empirical Kaplan-Meier up to
  each group's supported horizon, the model's conditional tail beyond, rescaled to meet exactly at
  the splice boundary. Long-horizon RMST/LTV use every observed event AND a principled tail. Each
  `HybridGroupCurve` records its boundary and source curves; `plot_survival` marks the boundary
  with a dotted line and a "data ends, model tail begins" note; CIs exist only on the empirical
  segment. A step-curve tail cannot launder a flat tail into extrapolation -- the hybrid stays
  truncated where the tail model's own support ends.
- `CoxPH(strata=[...])` -- stratified Cox, the standard remedy when
  `proportional_hazards_test` flags a categorical covariate: refit the same design with the
  offender stratified (its own baseline hazard per level, no coefficient, no PH assumption).
  The PH-violation warning now names the raw covariate and the exact `strata=` call. Prediction,
  `profile_grid`, `churn_risk_scores`, and all business outputs work unchanged, with each
  profile's curve drawn from its own stratum's baseline. Coefficients reference-matched to a bare
  lifelines stratified fit (with delayed entry).
- `ParametricSurvival(distribution=...)` -- parametric survival models (`weibull` default,
  `exponential`, `lognormal`, `loglogistic`) wrapping lifelines. Unlike Kaplan-Meier, a fitted
  distribution is defined at every tenure, so `rmst` / `survival_weighted_ltv` / `retention_at`
  extrapolate past observed support (`truncated=False`) for principled long-horizon LTV. Presents
  the same multi-group `SurvivalFunction` interface (A3), honors delayed entry, and exposes fitted
  parameters via `.params_` (Weibull `shape` reads the hazard trend). Survival functions are
  evaluated in closed form and reference-matched to lifelines across all four distributions.
- `logrank_test(design, by=...)` -- the log-rank test for group comparison, with a `LogRankReport`
  (per-group observed/expected table, chi-square statistic, degrees of freedom, p-value,
  `significant(alpha)`). Left-truncation aware: risk sets are built from the delayed-entry times,
  so a window-cut cohort is compared correctly. Reference-matched to lifelines on the no-entry case.
- Documentation site (MkDocs Material): tutorials, the bias-audit catalog, and autodoc API
  reference. A [scope page](scope.md) draws the contractual vs. non-contractual boundary.

## [0.4.0] -- 2026-06-08

Out-of-time validation and predictive metrics. Validation is a separate layer over predictions plus
a held-out design; it never reaches into estimator internals.

### Added

- `temporal_holdout(design, cutoff)` -- the out-of-time train/test split. Training is censored at
  the cutoff (no post-cutoff event leaks); the test cohort is the at-risk-at-cutoff set with
  post-cutoff outcomes on an evaluation clock. Single-spell and interval designs handled uniformly.
- `TestCohort` -- the evaluation-clock cohort produced by the split.
- `random_split(design)` -- the footgun, kept but warned: emits **VAL001** because a random split
  of a survival panel leaks future information.
- `concordance(model, test_cohort)` -- Harrell's C-index on the evaluation clock, model-agnostic
  across Cox-family, survival-function/KM, and raw risk arrays.
- `brier(model, test_cohort, times)` and `integrated_brier(...)` -- time-dependent IPCW Brier
  score and Integrated Brier Score, hand-rolled to keep the core dependency-light (no compiled
  extras). **VAL002** flags horizons beyond model support.
- `calibration(model, test_cohort, horizon)` -- reliability-diagram data: predicted survival by
  risk bin vs. Kaplan-Meier-observed survival. `plot_calibration(result)` renders it.
- `ValidationResult` contract (tidy `.table` + `.metadata`); the VAL001/002/003 ids are kept out of
  the design-time TNR registry by design.

## [0.3.1] -- 2026-06-07

Hardening pass: six correctness fixes, all covered by tests.

### Fixed

- `from_event_dates` now parses churn dates strictly -- a present-but-unparseable value raises
  instead of being silently coerced to "active" (which had inflated retention/LTV).
- `GroupCurve.effective_horizon` no longer collapses to 0 for all-censored cohorts, so RMST/LTV are
  positive and run to the supported horizon.
- `TimeVaryingCox.predict_survival` uses lifelines' centered partial hazard, consistent with its
  mean-centered baseline (was biased by a constant factor). Re-verified against an independent
  `CoxPHFitter` oracle rather than the implementation's own formula.
- Estimators call `ensure_estimable(design)`: fitting a design with unmapped statuses raises unless
  it has been audited, and a blocked strict audit leaves the design unfittable (a caught
  `AuditBlockedError` cannot bypass the guard).
- `encode_covariates` raises on unknown categorical levels instead of silently folding them into
  the baseline.

## [0.3.0] -- 2026-06-07

The time-varying data model -- the highest-architectural-impact release. Adds the interval
data shape; formal recurrent-event and multi-state estimators remain post-v1.0.

### Added

- `StudyDesign.from_intervals` -- the counting-process (start-stop) constructor: one row per
  (subject, interval), time-varying covariates, terminal-only event. Extends the canonical table
  additively (interval start/stop *are* the canonical entry/exit tenures).
- `TimeVaryingCox` -- leakage-safe time-varying Cox wrapping lifelines' `CoxTimeVaryingFitter`;
  `summary`, per-interval `risk_scores`, and `predict_survival(path)` via baseline-hazard
  integration along a covariate path.
- `landmark(design, landmark_time)` -- a lighter-weight alternative that builds a static landmark
  design (at-risk subjects, covariates as of the landmark, delayed entry) consumable by CoxPH/KM.
- `naive_vs_corrected_immortal_demo` -- the immortal-time payoff: a static "ever-upgraded" Cox shows
  an illusory protective effect while the time-varying model recovers the truth.

### Changed

- **Immortal-time prevention.** TNR004 now short-circuits to **pass** on interval designs: the
  future-looking attribute is encoded 0-before / 1-after, so the bias is structurally prevented,
  not merely warned about.

## [0.2.0] -- 2026-06-07

Risk modeling with static covariates: from "how is the cohort retaining?" to "which customers are
at risk, and why?"

### Added

- `CoxPH` -- Cox proportional hazards (static covariates) wrapping lifelines; `predict_survival`
  at covariate profiles produces the same `SurvivalFunction` the business outputs consume.
- `churn_risk_scores` -- per-customer risk score, survival at horizon, and cohort percentile.
- `CoxPH.proportional_hazards_test()` (Schoenfeld residuals) and `plot_log_log_survival` -- the PH
  diagnostic surface.
- `NelsonAalen` estimator + `CumulativeHazardFunction` and `plot_cumulative_hazard`.
- `StudyDesign.covariate_cols` / `covariate_mappings` / `encode_covariates`.

## [0.1.0] -- 2026-06-07

The correctness MVP. Theme: correct retention and LTV analysis for contractual subscription churn,
with the study-design audit as the hero feature.

### Added

- `StudyDesign` with two explicit, mutually-exclusive input schemas (`from_status`,
  `from_event_dates`) normalizing to one canonical internal table.
- The pluggable bias audit with stable public check IDs: **TNR001** (left-truncation),
  **TNR002** (time-origin), **TNR003** (exit mislabeling / informative censoring),
  **TNR004** (immortal-time, warn), **TNR005** (weak/over-extrapolated horizon, output-time).
  Block-by-default with a `strictness="warn"` opt-out; a clean cohort returns all-pass, zero
  warnings.
- `KaplanMeier` (delayed-entry aware, group comparison, CIs) behind a multi-group survival
  interface; the `SurvivalFunction` / `GroupCurve` abstraction the business layer consumes.
- Business outputs: `retention_at`, `rmst` (truncate-and-relabel, never silent extrapolation),
  period-correct `survival_weighted_ltv`, and `summarize` / `SummaryReport` carrying audit
  provenance.
- `plot_survival` (KM curves, CI bands, at-risk table, caveat stamp when a block is bypassed).
- `RetentionStudy` / `RetentionResult` -- the guided high-level workflow.
- Synthetic SVOD dataset (`load_svod_demo`, `svod_demo_truth`) and the headline
  `naive_vs_corrected_demo` pinning the left-truncation LTV dollar gap as a regression gate.
- Packaging: MIT license, pyproject/hatchling, ruff, pytest, GitHub Actions (Linux + Windows),
  Python 3.10+.

[Unreleased]: https://github.com/mbagalman/tenure/compare/v0.9.4...HEAD
[0.9.4]: https://github.com/mbagalman/tenure/releases/tag/v0.9.4
[0.9.3]: https://github.com/mbagalman/tenure/releases/tag/v0.9.3
[0.9.2]: https://github.com/mbagalman/tenure/releases/tag/v0.9.2
[0.9.1]: https://github.com/mbagalman/tenure/releases/tag/v0.9.1
[0.9.0]: https://github.com/mbagalman/tenure/releases/tag/v0.9.0
[0.5.1]: https://github.com/mbagalman/tenure/releases/tag/v0.5.1
[0.5.0]: https://github.com/mbagalman/tenure/releases/tag/v0.5.0
[0.4.0]: https://github.com/mbagalman/tenure/releases/tag/v0.4.0
[0.3.1]: https://github.com/mbagalman/tenure/releases/tag/v0.3.1
[0.3.0]: https://github.com/mbagalman/tenure/releases/tag/v0.3.0
[0.2.0]: https://github.com/mbagalman/tenure/releases/tag/v0.2.0
[0.1.0]: https://github.com/mbagalman/tenure/releases/tag/v0.1.0

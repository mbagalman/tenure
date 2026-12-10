# Mixed billing cycles, off-cycle churn, and upfront LTV

Most real subscription products do not run on a single cadence. One product often sells **monthly**,
**quarterly**, **semiannual**, and **annual** plans side by side. Subscribers mostly cancel at
renewal boundaries -- creating sharp periodic spikes in churn -- while a smaller share call support
and cancel **off-cycle** mid-period, sometimes with a pro-rated refund and sometimes without.

Continuous-time models treat every day as smooth, and continuous LTV assumes revenue accrues
continuously. This walkthrough shows the full discrete-billing workflow in Tenure:

1. The audit (`TNR007`) spots unmodeled renewal clustering when you omit billing cadence, and checks
   schedule alignment once you declare it.
2. `DiscreteHazard` separates point-in-time renewal opportunities from partial-exposure off-cycle
   intervals -- on compact `StudyDesign` inputs, with explicit calendar renewal anchors.
3. `survival_weighted_ltv` and `residual_ltv` compare **pro-rated** accrual against **upfront**
   non-refundable cycle-start revenue recognition.
4. Out-of-time `temporal_holdout` benchmarks `DiscreteHazard` against a cadence-aware baseline
   (`CoxPH(strata=["billing_cycle"])`) on the exact same supported horizons.

## 1. Simulate a mixed-cadence cohort with known truth

We generate 24 months of subscribers across all four cadences (`monthly`, `quarterly`,
`semiannual`, `annual`) with staggered signups, a mix of aligned and re-anchored renewal phases
(`cycle_anchor`), low continuous off-cycle churn (~0.9%/month), and sharp renewal-boundary spikes
(5.5% monthly, 14% quarterly, 22% semiannual, 32% annual).

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tenure

rng = np.random.default_rng(42)
h_off = 0.009
h_ren = {"monthly": 0.055, "quarterly": 0.14, "semiannual": 0.22, "annual": 0.32}
c_months = {"monthly": 1, "quarterly": 3, "semiannual": 6, "annual": 12}
lam_off = -np.log(1.0 - h_off)
lam_ren = {c: -np.log(1.0 - h) for c, h in h_ren.items()}

start_cal = pd.Timestamp("2023-01-01")
snapshot = pd.Timestamp("2025-01-01")
rows = []
cid = 0

for cyc in ("monthly", "quarterly", "semiannual", "annual"):
    cm = c_months[cyc]
    for _ in range(300):
        cid += 1
        origin = start_cal + pd.DateOffset(months=int(rng.integers(0, 14)))
        phase = int(rng.integers(0, cm)) if (cm > 1 and rng.random() < 0.5) else 0
        anchor = origin - pd.DateOffset(months=phase)
        plan = "pro" if rng.random() < 0.45 else "basic"
        mult = float(np.exp(-0.45 if plan == "pro" else 0.0))
        churn_date = pd.NaT

        m = 1
        while True:
            b_lo = origin + pd.DateOffset(months=m - 1)
            b_hi = origin + pd.DateOffset(months=m)
            if b_lo >= snapshot:
                break
            eff_hi = min(b_hi, snapshot)
            frac = (eff_hi - b_lo).days / max((b_hi - b_lo).days, 1)
            if rng.random() < -np.expm1(-lam_off * mult * frac):
                d_off = max(round((eff_hi - b_lo).days * float(rng.uniform(0.25, 0.75))), 4)
                cand = b_lo + pd.to_timedelta(d_off, unit="D")
                if cand <= snapshot:
                    churn_date = cand
                break
            mo_from_anc = (b_hi.year - anchor.year) * 12 + (b_hi.month - anchor.month)
            if b_hi <= snapshot and mo_from_anc > 0 and mo_from_anc % cm == 0:
                if rng.random() < -np.expm1(-lam_ren[cyc] * mult):
                    churn_date = b_hi
                    break
            m += 1

        rows.append(
            {
                "customer_id": f"c{cid}",
                "signup_date": origin,
                "cycle_anchor": anchor,
                "churn_date": churn_date,
                "billing_cycle": cyc,
                "plan": plan,
            }
        )

df = pd.DataFrame(rows)
```

## 2. The audit catches unmodeled renewal clustering (`TNR007`)

If you build a `StudyDesign` without telling Tenure about billing cycles, `TNR007` compares
observed boundary churn against exact exposure-weighted expectations across observed renewal
opportunities -- and warns that churn clusters far above smooth continuous expectation:

```python
undeclared = tenure.StudyDesign.from_event_dates(
    df,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",
    active_as_of=snapshot,
    analysis_start=start_cal,
    covariate_cols=["plan"],
)
rep_und = tenure.audit(undeclared)
tnr007_und = next(r for r in rep_und.results if r.check_id == "TNR007")
print(f"[{tnr007_und.status.value.upper()}] {tnr007_und.message}")
```

```text
[WARN] Churn clusters strongly on periodic renewal boundaries: 474/611 churns (77.6%) fall within
+/-2 days of a monthly anniversary vs. 16.4% expected from observed exposure (4.73x lift, p=9e-244).
```

Now pass `billing_cycle_col` and `cycle_anchor_col`. The input stays compact (one row per customer;
no pre-exploding to person-period rows), and `TNR007` confirms that the declared schedule aligns
with observed churn:

```python
design = tenure.StudyDesign.from_event_dates(
    df,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",
    active_as_of=snapshot,
    analysis_start=start_cal,
    billing_cycle_col="billing_cycle",
    cycle_anchor_col="cycle_anchor",
    covariate_cols=["plan", "billing_cycle"],
)
report = tenure.audit(design)
tnr007 = next(r for r in report.results if r.check_id == "TNR007")
print(f"[{tnr007.status.value.upper()}] {tnr007.message}")
```

```text
[PASS] Declared billing schedule alignment looks consistent across 5,665 observed renewal
opportunities: 474/611 churns (77.6%) fall within +/-3 days of a scheduled renewal and 137 (22.4%)
occur off-cycle.
```

## 3. Fit `DiscreteHazard` and compare upfront vs. pro-rated LTV

`DiscreteHazard` expands the design internally on calendar boundaries, estimates renewal-boundary
and off-cycle hazards jointly, and returns a standard `SurvivalFunction` whose curves plug straight
into `survival_weighted_ltv`, `summarize`, and `residual_ltv`.

Notice the difference between `billing_timing="prorated"` (continuous accrual / pro-rated refunds)
and `billing_timing="upfront"` (non-refundable payment collected at cycle start, earned by
post-jump `S(r)` over `0 <= r < horizon`):

```python
model = tenure.DiscreteHazard(
    link="cloglog",
    baseline="constant",
    renewal_tolerance=2.0,
).fit(design)

cadences = ["monthly", "quarterly", "semiannual", "annual"]
profiles = pd.DataFrame(
    {"plan": ["basic"] * 4, "billing_cycle": cadences},
    index=cadences,
)
curves = model.predict_survival(profiles, origin="2024-01-01")

margins = {"monthly": 15.0, "quarterly": 14.0, "semiannual": 13.0, "annual": 12.0}
ltv_pro = tenure.survival_weighted_ltv(
    curves,
    period_margin=margins,
    horizon=366.0,
    discount_rate=0.01,
    period="month",
    min_at_risk=1,
    billing_timing="prorated",
).set_index("group")
ltv_up = tenure.survival_weighted_ltv(
    curves,
    period_margin=margins,
    horizon=366.0,
    discount_rate=0.01,
    period="month",
    min_at_risk=1,
    billing_timing="upfront",
).set_index("group")

comparison = pd.DataFrame(
    {
        "prorated_1y_ltv": ltv_pro["ltv"],
        "upfront_1y_ltv": ltv_up["ltv"],
        "upfront_minus_prorated": ltv_up["ltv"] - ltv_pro["ltv"],
    }
).round(2)
print(comparison)
```

```text
            prorated_1y_ltv  upfront_1y_ltv  upfront_minus_prorated
group
monthly              125.51          125.38                   -0.13
quarterly            123.72          126.35                    2.63
semiannual           124.61          130.92                    6.31
annual               127.26          144.00                   16.74
```

For an annual subscriber on $12/month ($144/year upfront), 1-year upfront cohort LTV is the full
$144 collected at signup (even if they cancel mid-year without a refund), whereas pro-rated LTV
discounts for off-cycle attrition during the year.

Let's plot the discrete step curves alongside the upfront vs. pro-rated LTV contrast:

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
colors = {"monthly": "#1f77b4", "quarterly": "#ff7f0e", "semiannual": "#2ca02c", "annual": "#d62728"}
t_grid = np.linspace(0.0, 540.0, 541)

for cyc in cadences:
    s_vals = curves.survival_at(t_grid, group=cyc)["survival"].to_numpy()
    ax1.step(t_grid, s_vals, where="post", label=cyc, color=colors[cyc], linewidth=2.0)

ax1.set_title("DiscreteHazard survival by billing cadence")
ax1.set_xlabel("Tenure (days)")
ax1.set_ylabel("Survival probability S(t)")
ax1.set_ylim(0.0, 1.03)
ax1.grid(alpha=0.25)
ax1.legend(frameon=False)

x = np.arange(len(cadences))
w = 0.36
ax2.bar(x - w / 2, comparison["prorated_1y_ltv"], width=w, label="Pro-rated", color="#7aa6c2")
ax2.bar(x + w / 2, comparison["upfront_1y_ltv"], width=w, label="Upfront", color="#0f766e")
ax2.set_title("1-year cohort LTV: pro-rated vs. upfront")
ax2.set_xticks(x)
ax2.set_xticklabels(cadences)
ax2.set_ylabel("Expected LTV (USD)")
ax2.grid(axis="y", alpha=0.25)
ax2.legend(frameon=False)

fig.tight_layout()
```

![DiscreteHazard survival curves and upfront vs. pro-rated 1-year LTV across billing cadences](img/billing-cycles-fig1.png)

## 4. Mid-cycle residual LTV and out-of-time validation

In `residual_ltv(..., billing_timing="upfront")`, any payment at or before the snapshot
(`r <= active_as_of`) is already collected and excluded; only upcoming renewals inside
`(active_as_of, min(t0 + horizon, support_cap))` enter future cash flow, discounted by exact
fractional time to renewal.

And under a mid-cycle `temporal_holdout`, `DiscreteHazard` uses only prediction-time information
(holding as-of-cutoff cadence constant unless you explicitly pass `future_schedule`), outperforming
even a cadence-stratified `CoxPH(strata=["billing_cycle"])` when renewal phases vary across
subscribers:

```python
train, test = tenure.temporal_holdout(design, cutoff="2024-07-15")
disc_oot = tenure.DiscreteHazard(
    link="cloglog", baseline="constant", renewal_tolerance=2.0
).fit(train)
cox_strata = tenure.CoxPH(strata=["billing_cycle"]).fit(train)

eval_times = [30.0, 60.0, 90.0]
ibs_disc = tenure.integrated_brier(disc_oot, test, eval_times)
ibs_cox = tenure.integrated_brier(cox_strata, test, eval_times)
c_disc = tenure.concordance(disc_oot, test, horizon=90.0)
cal_disc = tenure.calibration(disc_oot, test, horizon=90.0, n_bins=5)

print(f"DiscreteHazard IBS:          {ibs_disc.estimate:.4f}")
print(f"Stratified CoxPH IBS:        {ibs_cox.estimate:.4f}")
print(f"DiscreteHazard C-index (90d): {c_disc.estimate:.3f}")
print(f"DiscreteHazard cal. error:    {cal_disc.metadata['calibration_error']:.4f}")
```

```text
DiscreteHazard IBS:          0.0668
Stratified CoxPH IBS:        0.0717
DiscreteHazard C-index (90d): 0.535
DiscreteHazard cal. error:    0.0225
```

Because only one binary covariate (`plan`) varies here and the four cadences have similar
annualized churn rates, single-horizon rank discrimination (90-day C-index) is modest; IBS
(`0.0668` vs. `0.0717`) and calibration error (`0.0225`) directly measure how well the model
predicts *when* renewal spikes land over the post-cutoff window.

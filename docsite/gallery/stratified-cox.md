# When one curve shape does not fit every plan

A Cox model is the standard way to ask *which* customers are at risk and by how much. It rests
on one assumption: groups differ by a constant multiple of risk at every tenure -- proportional
hazards. Monthly and annual subscribers break that assumption in almost every subscription
business. Monthly customers leave early and then settle; annual customers are locked in at
first and leave around renewal. No constant multiple describes both.

This walkthrough fits the model anyway, lets the diagnostic catch it, applies the one-argument
remedy, and checks all of it against known truth -- including what the unstratified model would
have cost in LTV.

## 1. The data

6,000 customers on two plans, acquired through two channels. The channel effect is a true,
constant hazard ratio: paid customers churn at **1.5x** the rate of organic ones, at every
tenure, on both plans. The plans differ in *shape*: monthly churn is front-loaded, annual churn
is back-loaded.

```python
import numpy as np
import pandas as pd

import tenure

SNAPSHOT = pd.Timestamp("2026-05-31")
SHAPE = {"monthly": 0.7, "annual": 2.0}    # Weibull shape: <1 early churn, >1 late churn
SCALE = {"monthly": 300.0, "annual": 420.0}
PAID_HR = 1.5


def true_survival(t, plan, paid=False):
    """S(t) under the generating model: Weibull baseline per plan, constant paid multiplier."""
    return np.exp(-(PAID_HR if paid else 1.0) * (t / SCALE[plan]) ** SHAPE[plan])


rng = np.random.default_rng(0)
n = 6000
signup = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.uniform(0, 700, size=n), unit="D")
plan = rng.choice(["monthly", "annual"], size=n)
channel = rng.choice(["organic", "paid"], size=n)
shape = np.where(plan == "monthly", SHAPE["monthly"], SHAPE["annual"])
scale = np.where(plan == "monthly", SCALE["monthly"], SCALE["annual"])
hazard_ratio = np.where(channel == "paid", PAID_HR, 1.0)
lifetime = scale * (rng.exponential(size=n) / hazard_ratio) ** (1.0 / shape)
churn = signup + pd.to_timedelta(lifetime, unit="D")
df = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(n)],
    "signup_date": signup,
    "churn_date": churn.where(churn <= SNAPSHOT),
    "plan": plan,
    "channel": channel,
})

study = tenure.StudyDesign.from_event_dates(
    df,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",
    active_as_of=SNAPSHOT,
    includes_pre_entry_churners=True,
    attest_origin_correct=True,
    covariate_cols=["plan", "channel"],
    group_cols=["plan"],
)
print("audit:", "all clear" if tenure.audit(study).clean else "findings remain")
```

```text
audit: all clear
```

The audit is clean, and that is the right answer: the *study design* is sound. What follows is
a modeling assumption, which the audit does not judge -- the model's own diagnostic does.

## 2. Fit the model everybody fits

```python
cox = tenure.CoxPH().fit(study)
cols = ["covariate", "hazard_ratio", "hazard_ratio_ci_lower", "hazard_ratio_ci_upper"]
print(cox.summary[cols].round(3).to_string(index=False))
```

```text
   covariate  hazard_ratio  hazard_ratio_ci_lower  hazard_ratio_ci_upper
plan_monthly         1.651                  1.559                  1.749
channel_paid         1.538                  1.452                  1.629
```

A tidy table with tight intervals. The paid hazard ratio is near the true 1.5. The plan row
says monthly customers churn at 1.65x the rate of annual ones -- a single number standing in
for a relationship that is far above that in the first months and reverses later. Nothing in
the table says so.

## 3. Ask the model whether its assumption holds

```python
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    diag = cox.proportional_hazards_test()
print(diag.table.round(4).to_string(index=False))
print(caught[0].message)
```

```text
   covariate  test_statistic  p_value status
channel_paid          7.1566   0.0075   fail
plan_monthly       1116.6175   0.0000   fail
Proportional-hazards assumption may be violated for ['channel_paid', 'plan_monthly'] (Schoenfeld p < 0.05). Remedies: refit stratified on the offending categorical covariate (CoxPH(strata=['channel', 'plan'])) or move to a time-varying model.
```

Plan fails by a wide margin, and the warning names the remedy and prints a call that
stratifies on everything flagged. Channel fails too, mildly -- and channel is, by construction, perfectly proportional. That is worth
knowing: forcing the wrong shape on one covariate distorts the residuals of the others, so a
second flag is often the first one's shadow. Fix the large violation and re-test before acting
on the small one.

The log-log plot shows the violation directly. Under proportional hazards the lines are
parallel; here they converge and then cross:

```python
by_plan = tenure.KaplanMeier().fit(study, by="plan")
ax = tenure.plot_log_log_survival(by_plan)
ax.set_title("Monthly vs annual: not parallel, so not proportional")
```

![Log-log survival curves for monthly and annual plans converging and crossing](img/stratified-cox-fig1.png)

## 4. The remedy is one argument

Stratifying gives each plan its own baseline curve, of whatever shape the data shows, while
channel keeps a single shared coefficient. It is a refit of the same design:

```python
strat = tenure.CoxPH(strata=["plan"]).fit(study)
print(strat.summary[cols].round(3).to_string(index=False))

retest = strat.proportional_hazards_test()
print(retest.table.round(4).to_string(index=False))
print("assumption holds:", retest.ok)
```

```text
   covariate  hazard_ratio  hazard_ratio_ci_lower  hazard_ratio_ci_upper
channel_paid         1.508                  1.423                  1.597
   covariate  test_statistic  p_value status
channel_paid          0.0784   0.7794   pass
assumption holds: True
```

Plan no longer has a coefficient -- that is the trade: you give up a single plan hazard ratio,
which was never a faithful summary. Channel's hazard ratio is essentially unchanged at about
1.5, and its diagnostic now passes cleanly. The mild channel flag was the shadow.

## 5. What the wrong shape would have cost

Both models predict a retention curve per plan. Compare them with the truth, for an organic
customer:

```python
rows = []
for name, model in [("unstratified", cox), ("stratified", strat)]:
    curves = model.predict_survival(model.profile_grid("plan"))
    ret = tenure.retention_at(curves, [30, 90, 365])
    ltv = tenure.survival_weighted_ltv(curves, period_margin=12.0, horizon=365.0)
    for plan_name in ["annual", "monthly"]:
        r = ret[ret["group"] == plan_name].set_index("horizon")["retention"]
        rows.append({"plan": plan_name, "model": name, "day 30": r[30.0], "day 90": r[90.0],
                     "day 365": r[365.0],
                     "1yr LTV": float(ltv.loc[ltv["group"] == plan_name, "ltv"].iloc[0])})

days = np.linspace(0.0, 365.0, 3651)
for plan_name in ["annual", "monthly"]:
    s = true_survival(days, plan_name)
    area = float(np.sum((s[1:] + s[:-1]) / 2.0) * (days[1] - days[0]))
    rows.append({"plan": plan_name, "model": "truth",
                 "day 30": float(true_survival(30.0, plan_name)),
                 "day 90": float(true_survival(90.0, plan_name)),
                 "day 365": float(true_survival(365.0, plan_name)),
                 "1yr LTV": 12.0 * area / 30.4375})

table = pd.DataFrame(rows).sort_values(["plan", "model"])
print(table.round({"day 30": 3, "day 90": 3, "day 365": 3, "1yr LTV": 2}).to_string(index=False))
```

```text
   plan        model  day 30  day 90  day 365  1yr LTV
 annual   stratified   0.995   0.956    0.477   114.54
 annual        truth   0.995   0.955    0.470   114.60
 annual unstratified   0.931   0.847    0.477   104.17
monthly   stratified   0.824   0.650    0.308    76.64
monthly        truth   0.819   0.650    0.318    76.85
monthly unstratified   0.889   0.761    0.295    86.20
```

The unstratified model says 7% of annual customers are gone by day 30. The truth is half a
percent. It understates a year of annual-plan value by about $10 per customer and overstates
monthly-plan value by about $10 -- so it narrows the gap between the plans by roughly half.
A pricing decision about an annual discount would be made on that gap. The stratified model
matches the truth to within about a point of retention and well under a dollar of LTV on both
plans.

Notice what did *not* go wrong: day-365 retention is within about two points of the truth in
both models. A check at
one long horizon would have passed the broken model. The error is in the shape, so it shows up
in anything that integrates over the curve -- which is what LTV does.

!!! note "Stratify, or model the change?"
    Stratifying suits a categorical covariate whose effect you do not need as a single number.
    For a numeric violator, bin it first. If the changing effect is itself the question -- how
    much riskier are monthly customers in month one than in month twelve -- use a
    [time-varying design](../tutorials/time-varying.md) instead.

## Where to go next

- [Risk modeling with Cox](../tutorials/risk-modeling.md) -- profiles, risk scores, and the
  diagnostic in reference form.
- [Is the model good enough to act on?](validating-a-churn-model.md) -- out-of-time validation
  of a fitted Cox model.
- [Mixed billing cycles & upfront LTV](billing-cycles.md) -- when churn lands *on* renewal
  dates, a discrete model beats stratified Cox.

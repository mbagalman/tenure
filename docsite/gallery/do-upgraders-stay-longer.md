# Do upgraders really stay longer?

Someone pulls the numbers: customers who upgraded to the premium tier retain far better than
customers who never did. A year in, 46% of upgraders are still subscribed against 17% of
everyone else. The proposal follows quickly -- discount the upgrade, push it in onboarding, and
watch retention climb.

In this walkthrough the upgrade does **nothing**. Every customer has the same churn behavior
whether or not they upgrade. The entire gap is an artifact called **immortal-time bias**, and
it appears in any analysis that groups customers by something that happens *after* signup:
upgraded, used a feature, contacted support, redeemed an offer.

## 1. The data

5,000 customers sign up together and are followed for 400 days. Lifetimes are identical in
distribution for everyone (260 days on average). Half the customers would accept an upgrade
offer at some point between day 30 and day 330 -- if they are still subscribed when it
arrives.

```python
import numpy as np
import pandas as pd

import tenure

SIGNUP = pd.Timestamp("2025-01-01")
WINDOW = 400.0
SNAPSHOT = SIGNUP + pd.to_timedelta(WINDOW, unit="D")
MEAN_DAYS = 260.0

rng = np.random.default_rng(0)
n = 5000
lifetime = rng.exponential(MEAN_DAYS, size=n)        # the same for everyone
upgrade_day = rng.uniform(30, 330, size=n)           # when the offer would be accepted
upgraded = (rng.random(n) < 0.5) & (upgrade_day < lifetime)
ids = np.array([f"C{i:05d}" for i in range(n)])
churn = pd.Series(SIGNUP + pd.to_timedelta(lifetime, unit="D")).where(lifetime <= WINDOW)

customers = pd.DataFrame({
    "customer_id": ids,
    "signup_date": SIGNUP,
    "churn_date": churn,
    "ever_upgraded": np.where(upgraded, "yes", "no"),
})
print(customers["ever_upgraded"].value_counts().to_string())
```

```text
ever_upgraded
no     3701
yes    1299
```

The condition `upgrade_day < lifetime` is the whole story. A customer can only upgrade on day
200 by still being a customer on day 200. Nobody who cancels in month one is ever counted as an
upgrader.

## 2. The analysis that sells the campaign

One row per customer, grouped by the final value of the flag -- the way the table arrives from
the warehouse:

```python
import warnings

naive = tenure.StudyDesign.from_event_dates(
    customers,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",
    active_as_of=SNAPSHOT,
    includes_pre_entry_churners=True,
    attest_origin_correct=True,
    covariate_cols=["ever_upgraded"],
    group_cols=["ever_upgraded"],
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")     # we print the finding ourselves in step 3
    naive_audit = tenure.audit(naive)

by_flag = tenure.KaplanMeier().fit(naive, by="ever_upgraded")
print(tenure.retention_at(by_flag, [90, 180, 365]).sort_values(["group", "horizon"])
      .round(3).to_string(index=False))
print(tenure.logrank_test(naive, by="ever_upgraded").summary)

naive_cox = tenure.CoxPH().fit(naive)
cols = ["covariate", "hazard_ratio", "hazard_ratio_ci_lower", "hazard_ratio_ci_upper"]
print(naive_cox.summary[cols].round(3).to_string(index=False))

ltv = tenure.survival_weighted_ltv(by_flag, period_margin=12.0, horizon=365.0)
print(ltv.sort_values("group")[["group", "ltv"]].round(2).to_string(index=False))
```

```text
group  horizon  retention  ci_lower  ci_upper  supported
   no     90.0      0.610     0.594     0.626       True
   no    180.0      0.378     0.362     0.393       True
   no    365.0      0.170     0.159     0.183       True
  yes     90.0      0.965     0.953     0.973       True
  yes    180.0      0.848     0.828     0.867       True
  yes    365.0      0.462     0.435     0.489       True
log-rank: chi2=638.396, df=1, p=7.461e-141 -- groups differ at alpha=0.05
        covariate  hazard_ratio  hazard_ratio_ci_lower  hazard_ratio_ci_upper
ever_upgraded_yes         0.373                  0.344                  0.404
group    ltv
   no  64.22
  yes 115.80
```

Every tool agrees. The curves are far apart, the log-rank test is overwhelming, the Cox model
reports that upgrading cuts churn risk by 63% with a tight interval, and the upgrader is worth
$52 more in the first year. At 96.5% retention on day 90, the upgraders barely churn at all in
their first three months.

That last number is the tell. They barely churn early because churning early *disqualifies*
them from the group.

```python
ax = tenure.plot_survival(by_flag, at_risk=False)
t = np.linspace(0.0, WINDOW, 300)
ax.plot(t, np.exp(-t / MEAN_DAYS), color="black", linestyle="--", linewidth=1.0,
        label="truth (everyone)")
ax.legend()
ax.set_title("The chart that sells the campaign -- and the truth")
```

![Naive retention curves by ever-upgraded flag, with the single true curve between them](img/do-upgraders-stay-longer-fig1.png)

One true curve, for everyone, runs between the two -- and one true first-year value, about
$77 at this margin, for upgraders and non-upgraders alike. The "yes" group was handed the survival
time it needed to qualify; the "no" group was left holding all of the early churn.

## 3. The audit had already said so

```python
for finding in naive_audit.warnings:
    print(f"[WARN] {finding.check_id}: {finding.message}")
    print("Remediation:", finding.remediation)
```

```text
[WARN] TNR004: Covariate(s) ['ever_upgraded'] have a level that appears only for higher-tenure customers -- a signature consistent with immortal-time bias. Grouped curves may show an illusory protective effect.
Remediation: If these covariates are genuinely set at origin (time-invariant), pass attest_invariant_covariates=[...]. For attributes that change after signup, use StudyDesign.from_intervals(...) with TimeVaryingCox or landmark(...).
```

The audit cannot know what `ever_upgraded` means. It can see the signature: one level of the
covariate appears only among customers with long tenure. The wording is "consistent with"
on purpose -- an attribute that really is fixed at signup can be attested and the warning
clears. This one is not fixed at signup, so the remediation applies.

## 4. The fix: let the flag change when the upgrade happens

Split each upgrader's history at the upgrade. Before it, they are an ordinary customer
(`upgraded = 0`); after it, an upgraded one (`upgraded = 1`). Their pre-upgrade time is then
counted where it belongs.

```python
end_day = np.minimum(lifetime, WINDOW)
churned = (lifetime <= WINDOW).astype(int)
up = upgraded

panel = pd.concat([
    # never upgraded: one interval
    pd.DataFrame({"customer_id": ids[~up], "start_day": 0.0, "end_day": end_day[~up],
                  "churned": churned[~up], "upgraded": 0}),
    # upgraders, before the upgrade: cannot end in churn
    pd.DataFrame({"customer_id": ids[up], "start_day": 0.0, "end_day": upgrade_day[up],
                  "churned": 0, "upgraded": 0}),
    # upgraders, after the upgrade
    pd.DataFrame({"customer_id": ids[up], "start_day": upgrade_day[up], "end_day": end_day[up],
                  "churned": churned[up], "upgraded": 1}),
]).sort_values(["customer_id", "start_day"], ignore_index=True)
panel["signup_date"] = SIGNUP
panel["period_start"] = SIGNUP + pd.to_timedelta(panel["start_day"], unit="D")
panel["period_end"] = SIGNUP + pd.to_timedelta(panel["end_day"], unit="D")

intervals = tenure.StudyDesign.from_intervals(
    panel,
    id_col="customer_id",
    origin_col="signup_date",
    interval_start_col="period_start",
    interval_end_col="period_end",
    event_col="churned",
    covariate_cols=["upgraded"],
)
fixed_audit = tenure.audit(intervals)
tnr004 = next(r for r in fixed_audit.results if r.check_id == "TNR004")
print(f"[{tnr004.status.value.upper()}] {tnr004.check_id}: {tnr004.message}")

tv = tenure.TimeVaryingCox().fit(intervals)
print(tv.summary.round(3).to_string(index=False))
```

```text
[PASS] TNR004: Interval (time-varying) design: future-looking attributes enter the risk set only after they occur, so immortal-time bias is structurally prevented.
covariate   coef  hazard_ratio  p_value
 upgraded -0.014         0.986    0.752
```

A hazard ratio of 0.99, indistinguishable from the true 1.0. Same customers, same churn dates,
same upgrade dates. The 63% protective effect is gone because it was never in the customers --
it was in the bookkeeping. And TNR004 now passes by construction: in an interval design a
future event cannot reach backward.

## 5. A lighter fix: decide at a landmark

If a full interval history is more than the question needs, pick a tenure and compare customers
by what was true *on that day*, among those still subscribed on that day:

```python
at_120 = tenure.landmark(intervals, landmark_time=120)
landmark_cox = tenure.CoxPH().fit(at_120)
cols = ["covariate", "hazard_ratio", "hazard_ratio_ci_lower", "hazard_ratio_ci_upper", "p_value"]
print(landmark_cox.summary[cols].round(3).to_string(index=False))
```

```text
covariate  hazard_ratio  hazard_ratio_ci_lower  hazard_ratio_ci_upper  p_value
 upgraded         0.975                  0.862                  1.103    0.686
```

Among customers still subscribed at day 120, those who had already upgraded churn afterward at
the same rate as those who had not. The interval is wider than the time-varying model's --
a landmark discards everyone who left before day 120 and ignores upgrades after it -- but the
answer is the same, and it is the question a retention team actually faces: *given what I know
about this customer today, what happens next?*

## 6. The three answers

```python
summary = pd.DataFrame([
    {"analysis": "static ever-upgraded (naive)",
     "hazard_ratio": float(naive_cox.summary["hazard_ratio"].iloc[0])},
    {"analysis": "time-varying upgrade",
     "hazard_ratio": float(tv.summary["hazard_ratio"].iloc[0])},
    {"analysis": "landmark at day 120",
     "hazard_ratio": float(landmark_cox.summary["hazard_ratio"].iloc[0])},
    {"analysis": "truth", "hazard_ratio": 1.0},
])
print(summary.round(3).to_string(index=False))
```

```text
                    analysis  hazard_ratio
static ever-upgraded (naive)         0.373
        time-varying upgrade         0.986
         landmark at day 120         0.975
                       truth         1.000
```

!!! warning "Fixing the bookkeeping does not make the result causal"
    Removing immortal time removes one specific, mechanical bias. On real data an honest
    time-varying hazard ratio below 1 still may not mean the upgrade *causes* retention:
    customers who choose to upgrade are often the engaged ones who would have stayed anyway.
    That question needs an experiment, or a holdout from the campaign.

## Where to go next

- [Time-varying covariates](../tutorials/time-varying.md) -- interval designs, covariate paths,
  and landmarking in reference form.
- [The bias audit](../audit-catalog.md) -- how TNR004 detects the signature and when an
  attestation is the right response.
- [Customers who come back](customers-who-come-back.md) -- another case where the unit of
  analysis decides the answer.

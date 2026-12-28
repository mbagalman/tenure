# Is retention really improving?

The dashboard has a tile that everybody likes: *share of each signup cohort still subscribed
today*. This year's cohort is at 74%, last year's at 37%, the year before at 12%. The slide
writes itself -- "retention is improving."

It is not. In this walkthrough the three cohorts are generated with **exactly the same churn
behavior**; the only thing that differs is how long each has had to cancel. The same table does
hide a real difference, though -- between acquisition channels -- and the dashboard tile cannot
see it. Kaplan-Meier curves and a log-rank test sort the two apart, and the business outputs put
a dollar figure on the one that is real.

## 1. The dashboard number

The synthetic business: 6,000 customers sign up between January 2024 and April 2026. Customers
acquired through paid channels stay 240 days on average; organic customers stay 400. Signup year
has no effect on anyone.

```python
import numpy as np
import pandas as pd

import tenure

SNAPSHOT = pd.Timestamp("2026-05-31")
MEAN_DAYS = {"organic": 400.0, "paid": 240.0}

rng = np.random.default_rng(0)
n = 6000
signup = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.uniform(0, 851, size=n), unit="D")
channel = rng.choice(["organic", "paid"], size=n)
lifetime = rng.exponential(np.where(channel == "paid", MEAN_DAYS["paid"], MEAN_DAYS["organic"]))
churn = signup + pd.to_timedelta(lifetime, unit="D")
df = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(n)],
    "signup_date": signup,
    "churn_date": churn.where(churn <= SNAPSHOT),  # NaT = still subscribed
    "channel": channel,
    "signup_year": signup.year.astype(str),
})

tile = df.assign(still_active=df["churn_date"].isna()).groupby("signup_year")["still_active"]
print(tile.agg(customers="size", share_active="mean").round(3))
```

```text
             customers  share_active
signup_year                         
2024              2594         0.124
2025              2582         0.366
2026               824         0.740
```

A sixfold "improvement" in two years. Every number in that table is correct, and the comparison
is meaningless: the 2024 cohort has had up to 29 months to cancel, the 2026 cohort at most five.
The tile compares customers at different ages and calls the difference retention.

## 2. Compare cohorts at the same age

A Kaplan-Meier curve asks the fair question -- of the customers who reached day *t*, how many
were still there -- and handles the customers who have not had time to reach day *t* yet as
censored, not as retained.

```python
study = tenure.StudyDesign.from_event_dates(
    df,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",
    active_as_of=SNAPSHOT,
    includes_pre_entry_churners=True,  # every signup is in the table, churned or not
    attest_origin_correct=True,        # signup_date is the true signup, not a window start
    group_cols=["signup_year", "channel"],
)
print("audit:", "all clear" if tenure.audit(study).clean else "findings remain")

by_year = tenure.KaplanMeier().fit(study, by="signup_year")
print(tenure.retention_at(by_year, [90, 180, 365]).sort_values(["group", "horizon"])
      .round(3).to_string(index=False))
```

```text
audit: all clear
group  horizon  retention  ci_lower  ci_upper  supported
 2024     90.0      0.759     0.742     0.775       True
 2024    180.0      0.568     0.549     0.587       True
 2024    365.0      0.317     0.299     0.335       True
 2025     90.0      0.748     0.731     0.764       True
 2025    180.0      0.554     0.534     0.573       True
 2025    365.0      0.308     0.287     0.330       True
 2026     90.0      0.739     0.704     0.771       True
 2026    180.0      0.608     0.551     0.661      False
 2026    365.0      0.608     0.551     0.661      False
```

At 90 days the three cohorts sit within two points of one another, inside each other's
confidence intervals. And look at the last column: for the 2026 cohort, 180 and 365 days are
`supported=False`. Nobody in that cohort has been a customer that long, so Tenure declines to
call the number a measurement -- the opposite of what the dashboard tile did.

## 3. The picture, and the test

```python
ax = tenure.plot_survival(by_year, at_risk=False)
t = np.linspace(0.0, 850.0, 300)
blend = 0.5 * np.exp(-t / MEAN_DAYS["organic"]) + 0.5 * np.exp(-t / MEAN_DAYS["paid"])
ax.plot(t, blend, color="black", linestyle="--", linewidth=1.0, label="truth (all cohorts)")
ax.legend()
ax.set_title("Three signup cohorts, one retention curve")
```

![Kaplan-Meier curves for three signup cohorts lying on the true curve](img/is-retention-improving-fig1.png)

Three curves on top of one dashed line. Curves that overlap this closely rarely need a test, but
a chart invites argument and a test ends it:

```python
year_test = tenure.logrank_test(study, by="signup_year")
print(year_test.table.sort_values("group").round(1).to_string(index=False))
print(year_test.summary)
```

```text
group    n  observed  expected
 2024 2594    2273.0    2316.0
 2025 2582    1638.0    1605.9
 2026  824     214.0     203.2
log-rank: chi2=2.258, df=2, p=0.3234 -- groups not distinguishable at alpha=0.05
```

The log-rank test compares the churns each cohort *had* with the churns it *would have had* if
all three shared one curve. Observed and expected agree to within a few percent; the
cohorts are not distinguishable. Retention did not improve. The cohorts are just younger.

## 4. The difference that is real

Run the same two steps on acquisition channel:

```python
by_channel = tenure.KaplanMeier().fit(study, by="channel")
print(tenure.retention_at(by_channel, [90, 180, 365]).sort_values(["group", "horizon"])
      .round(3).to_string(index=False))

channel_test = tenure.logrank_test(study, by="channel")
print(channel_test.table.sort_values("group").round(1).to_string(index=False))
print(channel_test.summary)
```

```text
  group  horizon  retention  ci_lower  ci_upper  supported
organic     90.0      0.799     0.784     0.813       True
organic    180.0      0.645     0.627     0.662       True
organic    365.0      0.404     0.384     0.424       True
   paid     90.0      0.704     0.687     0.720       True
   paid    180.0      0.473     0.454     0.492       True
   paid    365.0      0.217     0.200     0.234       True
  group    n  observed  expected
organic 3021    1877.0    2391.3
   paid 2979    2248.0    1733.7
log-rank: chi2=267.991, df=1, p=3.111e-60 -- groups differ at alpha=0.05
```

Paid customers had about 500 more cancellations than a shared curve would predict, and organic
customers about 500 fewer. This is the finding the dashboard tile could never show: it is
identical in every cohort, so a by-cohort table averages it away.

## 5. What the difference is worth

At a $12/month margin over the first year:

```python
ltv = tenure.survival_weighted_ltv(by_channel, period_margin=12.0, horizon=365.0)
ltv = ltv.sort_values("group")[["group", "ltv", "truncated"]]
ltv["true_ltv"] = [12.0 * m * (1.0 - np.exp(-365.0 / m)) / 30.4375
                   for m in (MEAN_DAYS[g] for g in ltv["group"])]
print(ltv.round(2).to_string(index=False))
```

```text
  group   ltv  truncated  true_ltv
organic 94.96      False     94.38
   paid 74.81      False     73.94
```

About $20 per customer in first-year value separates the two channels, and both estimates land
within a dollar of the truth. That is a number an acquisition budget can use: it is the most
extra you should pay to acquire an organic customer instead of a paid one.

!!! warning "A significant test is not a cause"
    The log-rank test says the channel curves differ. It does not say the channel *causes* the
    difference -- paid campaigns may simply reach a different kind of customer. Here the data
    is synthetic and the channel effect is built in; on real data, treat the result as a
    difference between groups, and adjust for what else differs between them with a
    [Cox model](../tutorials/risk-modeling.md).

## Where to go next

- [Retention and LTV](../tutorials/retention-and-ltv.md) -- the business-output layer in depth.
- [When one curve shape does not fit every plan](stratified-cox.md) -- the next step, when
  groups differ in *shape* and not just level.
- [The $10 mistake](the-ltv-gap.md) -- a comparison across cohorts goes wrong a second way when
  the older cohort's early churners are missing from the table.

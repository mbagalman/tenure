# Customers who come back

Streaming customers cancel and come back -- after a season ends, when a new show lands, when a
promotion arrives. Your billing data then has one row per **subscription**, and the same
customer appears more than once. That is not a data-quality problem; it is two different
business questions hiding in one table:

- *How long does a subscription last?* -- the unit is the subscription.
- *What is a customer worth?* -- the unit is the person, comebacks included.

This walkthrough answers both, on synthetic data with known truth, and shows the two traps along
the way: a pooled curve that mixes first and returning subscriptions, and a "comeback rate" that
quietly undercounts.

## 1. The data, and why Tenure refuses it as-is

The synthetic business: 4,000 customers sign up between January 2023 and March 2026. A first
subscription lasts 300 days on average; after a cancellation, 40% of customers come back
(typically within two months), and a returning subscription lasts 150 days on average -- the
same 40% chance of another comeback applies every time.

```python
import numpy as np
import pandas as pd

import tenure

SNAPSHOT = pd.Timestamp("2026-05-31")
rng = np.random.default_rng(0)
rows = []
for cid in range(4000):
    start = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.uniform(0, 1185), unit="D")
    spell = 1
    while True:
        mean_days = 300.0 if spell == 1 else 150.0
        end = start + pd.to_timedelta(rng.exponential(mean_days), unit="D")
        cancel = end if end <= SNAPSHOT else pd.NaT
        rows.append({"customer_id": f"C{cid:04d}", "spell": spell, "start": start,
                     "cancel": cancel})
        if pd.isna(cancel) or rng.random() >= 0.4:  # still subscribed, or gone for good
            break
        start = end + pd.to_timedelta(rng.exponential(60.0), unit="D")  # the comeback
        if start > SNAPSHOT:
            break
        spell += 1
subs = pd.DataFrame(rows)
print(len(subs), "subscriptions from", subs["customer_id"].nunique(), "customers")

try:
    tenure.StudyDesign.from_event_dates(
        subs, id_col="customer_id", origin_col="start", churn_date_col="cancel",
        active_as_of=SNAPSHOT,
    )
except tenure.TenureValidationError as err:
    print(err)
```

```text
5654 subscriptions from 4000 customers
1654 duplicate value(s) in id_col='customer_id'. Each row must be one analysis unit. Pass a per-spell unique key (e.g. subscription_id) as id_col, or choose a dedup_policy: 'keep-first' (unbiased) or 'keep-most-recent' (warns -- win-back selection bias).
```

Kaplan-Meier treats each row as an independent subject. Feeding it a customer's three
subscriptions as three "customers" -- or silently keeping one of them -- answers a question
nobody asked. So Tenure stops and makes you choose the unit.

## 2. How long does a subscription last?

Make the subscription the unit: give each one its own id. And because a comeback is a different
kind of subscription, label it -- a returning customer already knows what they are getting,
and here they leave twice as fast:

```python
subs["subscription_id"] = subs["customer_id"] + "-" + subs["spell"].astype(str)
subs["spell_type"] = np.where(subs["spell"] == 1, "first", "returning")

study = tenure.StudyDesign.from_event_dates(
    subs, id_col="subscription_id", origin_col="start", churn_date_col="cancel",
    active_as_of=SNAPSHOT, analysis_start="2023-01-01", group_cols=["spell_type"],
)
tenure.audit(study)
km = tenure.KaplanMeier().fit(study, by="spell_type")
print(tenure.rmst(km, horizon=365).round(1).to_string(index=False))
print(tenure.logrank_test(study, by="spell_type").summary)
```

```text
    group  requested_horizon  effective_horizon  rmst  truncated
    first              365.0              365.0 212.8      False
returning              365.0              365.0 134.4      False
log-rank: chi2=493.822, df=1, p=2.1e-109 -- groups differ at alpha=0.05
```

In its first year, a first subscription lasts 213 days on average; a returning one, 134. A
single pooled curve would describe neither -- it would be a blend whose mix shifts as your
business ages and accumulates returners.

```python
ax = tenure.plot_survival(km, at_risk=False)
ax.set_title("First vs returning subscriptions")
```

![Survival of first vs returning subscriptions](img/customers-who-come-back-fig1.png)

!!! note "One subscription per row is not quite independent"
    The same person's subscriptions are related (here they are not, because the data is
    synthetic). On real data the curves are still the right estimates, but confidence
    intervals are somewhat optimistic when many customers contribute several subscriptions.

`dedup_policy="keep-first"` is a shortcut to the first-subscription reading on its own: it keeps
each customer's earliest subscription (by start date, whatever order the rows arrive in), an
unbiased sample of first subscriptions. `"keep-most-recent"` warns, because it throws away
exactly the subscriptions that ended in a cancellation followed by a comeback.

## 3. Will they come back? That is a survival question too

The obvious comeback rate -- of the subscriptions that were cancelled, the share followed by
another one -- is wrong in a familiar way. Someone who cancelled last week has not *had time*
to come back yet, and counts as a "no". Time from cancellation to return is a duration with
censoring, so measure it like one: the clock starts at the cancellation, the "event" is the
return, and anyone who has not returned by the snapshot is censored there.

```python
subs = subs.sort_values(["customer_id", "spell"])
subs["returned_on"] = subs.groupby("customer_id")["start"].shift(-1)
cancelled = subs[subs["cancel"].notna()]
print(f"naive comeback rate: {cancelled['returned_on'].notna().mean():.1%}")

comebacks = tenure.StudyDesign.from_event_dates(
    cancelled, id_col="subscription_id", origin_col="cancel", churn_date_col="returned_on",
    active_as_of=SNAPSHOT, analysis_start="2023-01-01",
)
tenure.audit(comebacks)
not_back = tenure.KaplanMeier().fit(comebacks)
stay_gone = tenure.retention_at(not_back, [30, 90, 365])
stay_gone["came_back"] = 1 - stay_gone["retention"]
print(stay_gone[["horizon", "came_back"]].round(3).to_string(index=False))
```

```text
naive comeback rate: 36.0%
 horizon  came_back
    30.0      0.158
    90.0      0.304
   365.0      0.385
```

The survival estimate says 38.5% come back within a year (the truth here is 40%); the naive rate
says 36%, and it gets worse the more recent cancellations you have. "Retention" in this design
reads as "still gone", so `1 - retention` is the comeback curve.

## 4. What is a customer worth, comebacks included?

A customer's value is their first subscription plus whatever their comebacks bring. If every
cancellation has the same chance `p` of a comeback, and returning subscriptions are alike, the
comebacks form a simple chain:

`customer value = V(first) + V(returning) * p / (1 - p)`

Lifetime values come from hybrid curves (Kaplan-Meier where there is data, a fitted exponential
tail beyond), at a $10 monthly margin, without discounting so the truth has a closed form:

```python
para = tenure.ParametricSurvival("exponential").fit(study, by="spell_type")
value = tenure.survival_weighted_ltv(
    tenure.hybrid_survival(km, para), period_margin=10.0, horizon=3650.0
).set_index("group")["ltv"]
v_first, v_return = value["first"], value["returning"]
p = float(stay_gone.loc[stay_gone["horizon"] == 365.0, "came_back"].iloc[0])

pooled_design = tenure.StudyDesign.from_event_dates(
    subs, id_col="subscription_id", origin_col="start", churn_date_col="cancel",
    active_as_of=SNAPSHOT, analysis_start="2023-01-01",
)
pooled = tenure.hybrid_survival(
    tenure.KaplanMeier().fit(pooled_design),
    tenure.ParametricSurvival("exponential").fit(pooled_design),
)
pooled_ltv = tenure.survival_weighted_ltv(pooled, period_margin=10.0, horizon=3650.0)
v_pooled = float(pooled_ltv["ltv"].iloc[0])

month = 30.4375
truth = 10.0 * 300 / month + 0.4 * (10.0 * 150 / month) / (1 - 0.4)
print(pd.DataFrame(
    {"customer value": [v_pooled, v_first, v_first + v_return * p / (1 - p), truth]},
    index=["all subscriptions pooled", "first subscription only",
           "first + comebacks", "truth"],
).round(2).to_string())
```

```text
                          customer value
all subscriptions pooled           84.29
first subscription only            97.86
first + comebacks                 128.07
truth                             131.42
```

Both shortcuts undervalue the customer. The first subscription alone misses a quarter of their
value -- the comebacks. The pooled curve is worse: it values a *subscription*, an average of
long first ones and short returning ones, not a person. Adding the comeback chain lands within
about 3% of the truth.

!!! warning "The comeback chain is a model"
    It assumes every cancellation has the same comeback chance and every returning subscription
    behaves alike. Check both on your data: fit the comeback curve separately for first and
    later cancellations, and the subscription curve separately for second and later spells. If
    they differ, extend the chain one step at a time. Formal recurrent-event models are on the
    roadmap after 1.0.

!!! note "Merging short gaps? Move the snapshot back"
    Many businesses treat a cancellation followed by a quick return -- a failed payment fixed
    within a week, say -- as no cancellation at all, and merge the two subscriptions. That is a
    reasonable definition, but it creates a trap at the edge of the data: a customer who
    cancelled three days before the snapshot might still be inside their grace window, so you
    cannot yet tell a churn from a blip. Calling them churned overstates churn; calling them
    active understates it. With a grace window of `G` days, analyze as of `snapshot - G`, and use
    the data up to the real snapshot only to decide which cancellations became returns.

## Where to go next

- [Retention and LTV](../tutorials/retention-and-ltv.md) -- including what each *current*
  customer is worth from here, with `residual_ltv`.
- [A 3-year LTV from 2 years of data](three-year-ltv.md) -- why the hybrid curves above can
  reach a ten-year horizon.

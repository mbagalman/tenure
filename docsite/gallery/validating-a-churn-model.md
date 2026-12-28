# Is the model good enough to act on?

You have a churn model. The retention team wants to send a save offer to the customers it
ranks as riskiest, and finance wants to use its survival predictions in next year's forecast.
Before either happens, somebody asks the reasonable question: how good is it?

"The C-index is 0.61" is the usual answer, and it is nearly useless by itself. Is 0.61 poor?
Compared with what? This walkthrough validates a model the honest way -- trained on the past,
scored on the future -- and then gives the score its two missing reference points: the floor (a
model that knows nothing about individual customers) and the ceiling (a model that knows the
true risk of every customer, which synthetic data lets us build).

## 1. The data, and the split you should not use

8,000 customers. Plan and acquisition channel truly drive churn; device is noise that the
model is given anyway.

```python
import warnings

import numpy as np
import pandas as pd

import tenure

SNAPSHOT = pd.Timestamp("2026-05-31")
PLAN_EFFECT = {"basic": 0.0, "standard": -0.4, "premium": -0.8}   # log hazard ratios
PAID_EFFECT = 0.6

rng = np.random.default_rng(0)
n = 8000
signup = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.uniform(0, 760, size=n), unit="D")
plan = rng.choice(["basic", "standard", "premium"], size=n)
channel = rng.choice(["organic", "paid"], size=n)
device = rng.choice(["tv", "mobile", "web"], size=n)             # no effect on churn
true_log_risk = (
    np.array([PLAN_EFFECT[p] for p in plan]) + np.where(channel == "paid", PAID_EFFECT, 0.0)
)
lifetime = rng.exponential(330.0, size=n) / np.exp(true_log_risk)
churn = signup + pd.to_timedelta(lifetime, unit="D")
df = pd.DataFrame({
    "customer_id": [f"C{i:05d}" for i in range(n)],
    "signup_date": signup,
    "churn_date": churn.where(churn <= SNAPSHOT),
    "plan": plan,
    "channel": channel,
    "device": device,
})

study = tenure.StudyDesign.from_event_dates(
    df,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",
    active_as_of=SNAPSHOT,
    includes_pre_entry_churners=True,
    attest_origin_correct=True,
    covariate_cols=["plan", "channel", "device"],
)
print("audit:", "all clear" if tenure.audit(study).clean else "findings remain")

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    tenure.random_split(study)
print(caught[0].message)
```

```text
audit: all clear
VAL001_RANDOM_SPLIT: random splitting is not forward-in-time, so a customer's future can leak into training. Prefer temporal_holdout(design, cutoff) for honest out-of-time validation.
```

A random split is the habit from every other kind of modeling, and here it is the wrong one.
The model will be used to predict what happens *after today*; a random split lets it train on
customers whose outcomes lie in the test period's future. The function exists, and it tells you
not to rely on it.

## 2. Train on the past, score on the future

```python
train, test = tenure.temporal_holdout(study, cutoff="2025-07-01")
print(f"test cohort: {test.n} customers active on the cutoff, "
      f"{int(test.table['eval_event'].sum())} of whom churned afterward")
print(test.table.head(3).round(1).to_string(index=False))

cox = tenure.CoxPH().fit(train)
print(cox.summary[["covariate", "hazard_ratio", "p_value"]].round(3).to_string(index=False))
```

```text
test cohort: 2972 customers active on the cutoff, 1660 of whom churned afterward
    id  eval_start  eval_duration  eval_event     plan channel device
C00000        62.9          334.0           0 standard organic     tv
C00001       342.0          334.0           0 standard organic     tv
C00002       515.9           30.5           1  premium    paid     tv
    covariate  hazard_ratio  p_value
 plan_premium         0.475    0.000
plan_standard         0.678    0.000
 channel_paid         1.960    0.000
    device_tv         1.014    0.765
   device_web         1.087    0.071
```

Training data is cut off on 1 July 2025: nothing after that date reaches the model, including
the fact that a customer later churned. The test cohort is everyone subscribed on that date,
with a clock that starts there -- `eval_start` is the tenure they had already reached,
`eval_duration` and `eval_event` are what happened next.

The fitted effects are close to the generating ones (premium `exp(-0.8) = 0.45`, standard
`exp(-0.4) = 0.67`, paid `exp(0.6) = 1.82`), and device comes out as the noise it is.

## 3. Does it rank customers correctly?

The C-index is the share of comparable customer pairs in which the model gave the higher risk
to the one who churned first. Here it is with its floor and its ceiling:

```python
baseline = tenure.KaplanMeier().fit(train)       # one curve for everyone
oracle_risk = (
    pd.Series(true_log_risk, index=df["customer_id"]).reindex(test.table["id"]).to_numpy()
)

ranking = pd.DataFrame([
    {"model": "no customer information (KM)",
     "c_index": tenure.concordance(baseline, test, horizon=180).estimate},
    {"model": "fitted Cox", "c_index": tenure.concordance(cox, test).estimate},
    {"model": "true risk (oracle)", "c_index": tenure.concordance(oracle_risk, test).estimate},
])
print(ranking.round(3).to_string(index=False))
```

```text
                       model  c_index
no customer information (KM)    0.500
                  fitted Cox    0.611
          true risk (oracle)    0.615
```

On a scale that runs from 0.5 to 1.0, a score of 0.61 looks weak. On the scale that actually
applies here -- 0.500 to 0.615 -- the model has captured essentially everything there is to
capture. Even perfect knowledge of every customer's risk ranks only about 61% of pairs correctly,
because when a customer churns is mostly chance; risk tilts the odds, it does not set the date.

On real data there is no oracle, but the lesson carries: judge a C-index against a baseline and
against competing models on the same test cohort, never against 1.0.

## 4. Are the probabilities right?

Ranking is enough to choose who gets the save offer. A forecast needs more -- the predicted
probabilities themselves must be accurate. The Brier score measures that (squared error,
lower is better), weighted so that censored customers do not bias it:

```python
grid = [30, 60, 90, 180, 270]
print(tenure.brier(cox, test, grid).table.round(4).to_string(index=False))

accuracy = pd.DataFrame([
    {"model": "no customer information (KM)",
     "integrated_brier": tenure.integrated_brier(baseline, test, grid).estimate},
    {"model": "fitted Cox", "integrated_brier": tenure.integrated_brier(cox, test, grid).estimate},
])
print(accuracy.round(4).to_string(index=False))
```

```text
 time  brier
 30.0 0.0726
 60.0 0.1245
 90.0 0.1590
180.0 0.2177
270.0 0.2327
                       model  integrated_brier
no customer information (KM)            0.1970
                  fitted Cox            0.1851
```

The score rises with the horizon because the outcome gets harder to call: at 30 days nearly
everyone is still subscribed, while by 270 days it is close to a coin flip (0.25 is what a
prediction of 50% scores on any outcome). The Cox model improves on the no-information
baseline by about 6% -- a modest gain, and an honest one. Two covariates explain only so much.

## 5. Does 70% mean 70%?

```python
cal = tenure.calibration(cox, test, horizon=180, n_bins=6)
print(cal.table.round(3).to_string(index=False))
print("calibration error:", round(cal.metadata["calibration_error"], 3))

ax = tenure.plot_calibration(cal)
ax.set_title("Predicted vs observed survival, 180 days after the cutoff")
```

```text
 bin  mean_predicted  observed   n
   0           0.388     0.421 496
   1           0.538     0.566 495
   2           0.608     0.608 495
   3           0.660     0.693 495
   4           0.726     0.717 495
   5           0.790     0.784 496
calibration error: 0.018
```

![Reliability diagram: six risk bins lying along the diagonal](img/validating-a-churn-model-fig1.png)

Customers are sorted into six bins by predicted 180-day survival; each bin's prediction is
compared with what a Kaplan-Meier estimate says actually happened to that bin. The points sit
close to the diagonal, and the average miss is under two percentage points. The riskiest bin
is predicted at 39% and observed at 42%; the safest is predicted at 79% and observed at 78%.
Numbers this close can go into a forecast.

## 6. How much would the score move on different customers?

One holdout gives one number. Cross-validation by customer gives a spread:

```python
cv = tenure.cross_validate(lambda: tenure.CoxPH(), study, k=5)
print(cv.table[["fold", "c_index", "n_test_subjects", "n_test_events"]].round(3)
      .to_string(index=False))
print(f"mean {cv.metadata['estimate']:.3f}, std {cv.metadata['std']:.3f}")
```

```text
 fold  c_index  n_test_subjects  n_test_events
    0    0.614             1600           1091
    1    0.609             1600           1123
    2    0.626             1600           1105
    3    0.615             1600           1094
    4    0.640             1600           1105
mean 0.621, std 0.012
```

The five folds range over about three points, which is the precision to keep in mind when
comparing two models: a difference of 0.005 in C-index is noise at this sample size.

This is a different question from the holdout's. Each fold contains customers from the whole
calendar range, so cross-validation measures how well the covariates separate risk -- it does
not test whether the model holds up *forward in time*. Use the temporal holdout for the
headline number and cross-validation for its error bar.

## 7. The verdict

| Question | Evidence | Answer |
|---|---|---|
| Can it choose who gets the save offer? | C-index 0.611 out-of-time, against a floor of 0.500 and a ceiling of 0.615 | Yes -- it ranks about as well as these inputs allow. |
| Can its probabilities go in a forecast? | Calibration error under 0.02 at 180 days | Yes, at horizons inside the validated window. |
| Is it much better than one curve for everyone? | Integrated Brier 0.185 vs 0.197 | Somewhat. Better inputs would help far more than a better algorithm. |

!!! note "Everything carries its provenance"
    Each result above is a `ValidationResult`: a tidy `.table` plus `.metadata` recording the
    cutoff, model type, train and test sizes, and how much of the scoring extrapolated beyond
    the fitted model's support. A validation number can be traced back to how it was produced.

## Where to go next

- [Out-of-time validation](../tutorials/validation.md) -- each metric in reference form,
  including model support and the `VAL` warnings.
- [When one curve shape does not fit every plan](stratified-cox.md) -- when the Cox model's own
  assumption needs checking before any of this.
- [Mixed billing cycles & upfront LTV](billing-cycles.md) -- the same validation used to choose
  between two competing models.

# Quickstart: the LTV gap

[Install Tenure](../installation.md), then run these examples in order.
You will estimate one year of customer lifetime value (LTV) with a $12 monthly
margin. The simulated streaming service lost cancellation records before
January 1, 2024. Counting surviving customers from signup gives them credit
for time when you could not observe churn. This is called left truncation.

## 1. Compare the estimates

```python
import tenure

result = tenure.naive_vs_corrected_demo()
print(f"naive LTV:      ${result['naive_ltv']:.2f}")
print(f"corrected LTV:  ${result['corrected_ltv']:.2f}")
print(f"true LTV:       ${result['true_ltv']:.2f}")
print(f"difference:     ${result['ltv_dollar_diff']:.2f} per customer")
```

```text
naive LTV:      $101.16
corrected LTV:  $90.81
true LTV:       $90.96
difference:     $10.35 per customer
```

The naive estimate exceeds the corrected estimate by **$10.35 per customer**.
The corrected estimate is $0.15 below the known value in the simulation.

To see the explanation the audit produces:

```python
print(result["audit"].to_markdown())
```

This prints the TNR001 finding -- the left-truncation warning that explains the gap -- and a
TNR006 finding: no churn is recorded before 2024-01-01, although about 532 were expected. The
data itself shows where the records begin.

## 2. Build it yourself

The demo reports one estimate for all customers. Here we use the same data
to estimate value separately for each subscription plan.

```python
df = tenure.load_svod_demo(with_left_truncation=True)

study = tenure.StudyDesign.from_event_dates(
    df,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",      # null churn date = still active
    active_as_of="2026-05-31",
    analysis_start="2024-01-01",
    event_observed_from="2024-01-01", # event recording starts here -> model delayed entry
    group_cols=["plan"],
)
```

The key line is `event_observed_from`. It tells Tenure that churn events were only *recorded*
starting 2024-01-01, so any customer who signed up earlier must enter the risk set with delayed
entry at the tenure they were first observed. Without it, the audit **warns and demands an
answer**: is your event history complete back to origin, or not? Answering honestly
(`includes_pre_entry_churners=False`) escalates the finding to a **block** -- the design cannot
be fit until delayed entry is modeled.

## 3. Audit before you trust a curve

```python
report = tenure.audit(study)          # raises AuditBlockedError on a blocking design
print(report.to_markdown())
```

The corrected design passes the audit. With direct estimator calls like
`KaplanMeier().fit(study)`, run `tenure.audit(study)` explicitly before fitting.
The [guided workflow](your-data.md) does this automatically.
See the [gallery walkthrough](../gallery/the-ltv-gap.md) for examples of warnings and blocks.

## 4. Fit and summarize

The audited design now flows into a Kaplan-Meier fit and the business outputs:

```python
km = tenure.KaplanMeier().fit(study, by="plan")
summary = tenure.summarize(
    km,
    period_margin=12.0,    # $12 per month
    ltv_horizon=365.0,     # horizon in days
    audit_report=report,   # provenance travels with the output
)
print(summary.to_markdown())
```

Read one plan at a time. Retention estimates the share still subscribed at each
horizon. Restricted mean survival time (RMST) estimates the average days subscribed
within that horizon. LTV converts that time into expected margin. Check for a
shortened horizon before comparing plans.

## Next steps

- [Using your own data](your-data.md) -- load a CSV and run a guided study.
- [Retention and LTV](retention-and-ltv.md) -- the business outputs in depth.
- [Risk modeling with Cox](risk-modeling.md) -- move from cohort retention to per-customer risk.
- [The bias audit](../audit-catalog.md) -- the full TNR001-TNR007 catalog.

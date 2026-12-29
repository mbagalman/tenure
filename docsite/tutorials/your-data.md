# Using your own data

Start with a question such as "What fraction of subscribers will still be active
after 90 days?" You need signup dates, cancellation dates, and a date through
which you know who was still active. Include both active and churned customers.

## 1. Read a subscription export

This example creates a small CSV in memory. Replace the `StringIO(...)` argument
to `pd.read_csv` with your file path, such as `"subscriptions.csv"`. Keep IDs as
strings so leading zeros survive.

```python
from io import StringIO

import pandas as pd
import tenure

df = pd.read_csv(StringIO('''customer_id,signup_date,churn_date
001,2025-01-01,2025-02-10
002,2025-01-01,2025-05-01
003,2025-01-01,
004,2025-01-01,
005,2025-01-01,
006,2025-01-01,
007,2025-01-01,
008,2025-01-01,
009,2025-01-01,
010,2025-01-01,
011,2025-01-01,
012,2025-01-01,
'''), dtype={"customer_id": str}, parse_dates=["signup_date", "churn_date"])
print(df.head())
```

- Use one row per subscription. For repeat customers, decide [which spell to study](../gallery/customers-who-come-back.md).
- Use the actual signup date, even when it predates your reporting window.
- Leave the churn date blank only for customers known to be active at the snapshot.
  If you have exit labels instead, see [`from_status`](../reference/study-design.md).

## 2. Set the observation window

This export includes every signup and cancellation from December 1, 2024 through December 31, 2025.
Use your own coverage dates. `active_as_of` is the last reliable snapshot date.
If a migration removed earlier cancellations, follow the [delayed entry example](quickstart.md)
and set `event_observed_from` to the first reliable recording date.

```python
study = tenure.RetentionStudy.from_event_dates(
    df,
    id_col="customer_id",
    origin_col="signup_date",
    churn_date_col="churn_date",
    analysis_start="2024-12-01",
    active_as_of="2025-12-31",
)
result = study.run()
print(result.audit.to_markdown())
```

`run()` audits before fitting. A block stops the fit. Review warnings and
`result.audit.not_evaluated` before using the numbers. With only two cancellations,
some checks have too little evidence. Verify the dates against the source records.
See the [audit catalog](../audit-catalog.md) for each finding.

## 3. Interpret retention and value

```python
print(result.retention([30, 90, 180]))
print(result.summary(period_margin=12.0, ltv_horizon=180).to_markdown())
```

By day 90, one of the twelve subscribers has left, so estimated retention is
11/12, about **91.7%**. By day 180, ten remain. The summary uses $12 of monthly
contribution margin and a 180-day horizon. Check the support flags and effective
horizon before reporting value. This small sample illustrates the calculation.

To compare plans or change how margin accrues, see [Retention and LTV](retention-and-ltv.md)
and [billing cycles](../gallery/billing-cycles.md).

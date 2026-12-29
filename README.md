# Tenure

Tenure is a Python library for estimating retention, customer lifetime value (LTV),
and churn risk when you record cancellations or non-renewals. It checks your study
for common sources of bias, including missing churn history and information that
would only become available later in a customer's lifetime.

**Beta** | [Documentation](https://mbagalman.github.io/tenure/) |
[API stability](https://mbagalman.github.io/tenure/stability/) |
[Changelog](https://mbagalman.github.io/tenure/changelog/)

## Install

Use Python 3.10 or newer.

```bash
python -m pip install tenure
```

## How much can missing churn history cost?

Imagine a billing migration that preserved old signup dates but lost cancellations
before the switch. Counting every surviving customer from signup inflates retention.
This example uses simulated streaming subscriptions with a known value, a $12 monthly
margin, and a one-year horizon.

```python
import tenure

result = tenure.naive_vs_corrected_demo()
print(f"Naive LTV:     ${result['naive_ltv']:.2f}")       # $101.16
print(f"Corrected LTV: ${result['corrected_ltv']:.2f}")   # $90.81
print(f"True LTV:      ${result['true_ltv']:.2f}")        # $90.96
print(result["audit"].to_markdown())
```

Accounting for when observation began lowers estimated LTV by **$10.35 per customer**.
The audit explains which assumptions produced the higher estimate.

## Start your analysis

- [Follow the quickstart](https://mbagalman.github.io/tenure/tutorials/quickstart/) to reproduce the example.
- [Use your own data](https://mbagalman.github.io/tenure/tutorials/your-data/) with `RetentionStudy.run()`, which audits before fitting Kaplan-Meier curves.
- If you fit an estimator directly, call `tenure.audit(study)` first. See the [audit catalog](https://mbagalman.github.io/tenure/audit-catalog/) for findings and fixes.
- [Browse worked examples](https://mbagalman.github.io/tenure/gallery/) for billing cycles, upgrades, and model validation.
- If customers simply go quiet, [check whether Tenure fits your data](https://mbagalman.github.io/tenure/scope/).

[Contributing](https://github.com/mbagalman/tenure/blob/main/CONTRIBUTING.md) |
[MIT license](https://github.com/mbagalman/tenure/blob/main/LICENSE)

# Example gallery

Complete, runnable analyses -- each one a story with a beginning (a business question), a
middle (the trap the audit catches), and an end (the corrected number, checked against ground
truth where the data is synthetic).

Every code block on these pages is executed by the test suite on every commit, so the gallery
cannot silently rot.

| Example | What it teaches |
|---|---|
| [The $10 mistake](the-ltv-gap.md) | Left truncation: how a warehouse migration silently inflates LTV, and the audit escalation (warn -> attest -> block -> fix) that stops it. Synthetic data with known truth. |
| [A 3-year LTV from 2 years of data](three-year-ltv.md) | Principled projection: Kaplan-Meier truncates at the data's edge; parametric and hybrid curves reach the horizon -- and land within ~1% of the known truth. |
| [Customers who come back](customers-who-come-back.md) | Resubscribers: why repeated customer ids are refused, subscription-level vs customer-level value, the comeback rate that undercounts, and customer value with win-backs included -- checked against known truth. |
| [Mixed billing cycles & upfront LTV](billing-cycles.md) | Discrete billing cycles: `TNR007` catching unmodeled renewal spikes, `DiscreteHazard` separating renewal opportunities from off-cycle churn, upfront vs. pro-rated LTV, and out-of-time validation against stratified Cox. |
| [Real data: Spanish motor insurance](spanish-motor-insurance.md) | End-to-end proof on 53,502 real contracts (CC BY 4.0): `TNR006` pinpointing a genuine 35-year window cut (`2015-11-02`), `TNR007` catching real renewal clustering (93% on-renewal), 2× 5-year survivorship bias corrected, and `DiscreteHazard` upfront LTV. |
| [Real data: Telco churn](telco-churn.md) | The most famous churn dataset, ingested with its assumptions stated out loud: the tenure-to-dates recipe, the survivorship question the audit makes you answer, and the classic contract-type results. |

!!! note "Running the examples"
    The synthetic examples run as-is (`pip install` Tenure and paste). The real-data examples
    (Spanish motor insurance and Telco) each need one local CSV -- download instructions are on
    their pages.

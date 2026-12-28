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
| [Is retention really improving?](is-retention-improving.md) | Cohort comparison: why "share of each cohort still active" manufactures a trend out of cohort age, how Kaplan-Meier and the log-rank test show three identical cohorts are identical, and how the same tools find and price the channel difference that is real. Synthetic data with known truth. |
| [When one curve shape does not fit every plan](stratified-cox.md) | Cox and its assumption: a monthly-vs-annual proportional-hazards violation caught by the diagnostic, the one-argument stratified remedy, and the $10-per-customer LTV error the unstratified model would have made -- checked against known truth. |
| [Do upgraders really stay longer?](do-upgraders-stay-longer.md) | Immortal-time bias: a static "ever upgraded" flag invents a 63% reduction in churn for an upgrade that does nothing; `TNR004` flags it, and a time-varying design or a landmark recovers the true hazard ratio of 1.0. |
| [Is the model good enough to act on?](validating-a-churn-model.md) | Validation end to end: the random split that warns, the temporal holdout, and a C-index read against its floor and its true ceiling, followed by Brier score, calibration, and cross-validated error bars. |
| [Mixed billing cycles & upfront LTV](billing-cycles.md) | Discrete billing cycles: `TNR007` catching unmodeled renewal spikes, `DiscreteHazard` separating renewal opportunities from off-cycle churn, upfront vs. pro-rated LTV, and out-of-time validation against stratified Cox. |
| [Real data: Spanish motor insurance](spanish-motor-insurance.md) | End-to-end proof on 53,502 real contracts (CC BY 4.0): `TNR006` pinpointing a genuine 35-year window cut (`2015-11-02`), `TNR007` catching real renewal clustering (93% on-renewal), 2× 5-year survivorship bias corrected, and `DiscreteHazard` upfront LTV. |
| [Real data: Telco churn](telco-churn.md) | The most famous churn dataset, ingested with its assumptions stated out loud: the tenure-to-dates recipe, the survivorship question the audit makes you answer, and the classic contract-type results. |

!!! note "Running the examples"
    The synthetic examples run as-is (`pip install` Tenure and paste). The real-data examples
    (Spanish motor insurance and Telco) each need one local CSV -- download instructions are on
    their pages.

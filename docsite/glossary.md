# Glossary

## Customers and dates

| Term | Meaning |
|---|---|
| Churn event | The recorded end of a subscription, such as cancellation or non-renewal. |
| Spell | One continuous subscription. A returning customer can have several spells. |
| Origin and tenure | Origin is when the subscription began. Tenure is elapsed time since that date. |
| Risk set | The customers under observation who could still churn at a particular tenure. |
| Right censoring | Observation ends before you see churn. An active customer contributes time through the snapshot. |
| Left truncation (delayed entry) | A customer must remain subscribed long enough to enter your records. Count them in the risk set only from their first observable tenure. |
| Immortal-time bias | Classifying someone as an upgrader from signup credits the upgrade with time they had to survive to qualify. |
| SVOD | Subscription video on demand, the streaming business used in the simulated examples. |

## Retention and value

| Term | Meaning |
|---|---|
| Kaplan-Meier (KM) | A step-by-step estimate of the probability of remaining subscribed, accounting for censoring. |
| Horizon | The point in time you want to estimate, such as 365 days after signup. |
| Support | How much evidence remains at a given tenure. A long horizon can have too few customers left to estimate retention reliably. |
| Restricted mean survival time (RMST) | Expected time subscribed up to a chosen horizon. It equals the area under the retention curve up to that point. |
| Lifetime value (LTV) | Expected contribution margin over the chosen horizon, weighted by the probability of remaining subscribed. Residual LTV counts future margin for a customer still active today. |
| Confidence interval (CI) | A range that describes sampling uncertainty around an estimate. |

## Risk and validation

| Term | Meaning |
|---|---|
| Covariate | A model input, such as plan or usage, measured when it becomes available. |
| Hazard | The instantaneous churn rate among customers who are still subscribed. |
| Hazard ratio (HR) | A comparison of two hazards. A ratio of 1 means equal rates. |
| Proportional hazards (PH) | The Cox model assumption that a hazard ratio for two fixed profiles stays constant over time within a stratum. |
| Concordance (C-index) | How often the model ranks a comparable pair of customers in the correct order of churn risk. |
| Calibration | Agreement between predicted probabilities and observed outcomes. |
| Inverse probability of censoring weighting (IPCW) | Gives more weight to observable outcomes when similar observations are more likely to be censored. |
| Brier score and integrated Brier score (IBS) | Mean squared probability error at a horizon and its average over a time range. Lower values indicate smaller errors. |

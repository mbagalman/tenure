# Real data: Spanish motor insurance portfolio

<!-- requires-file: data/spanish_motor_insurance/Motor vehicle insurance data.csv -->

The [Telco walkthrough](telco-churn.md) shows what Tenure does when a public dataset lacks real
dates. This page is its companion: an **authentic, longitudinal contractual portfolio** with real
inception dates, renewal dates, lapse dates, mixed billing cycles, and a genuine 35-year
observation-window cut -- where Tenure's audit catches **two real design problems** (`TNR006` and
`TNR007`) without a single synthetic tweak.

## 0. Get the data

Download `Motor vehicle insurance data.csv` (and its codebook `Descriptive of the variables.xlsx`)
from Mendeley Data -- **Dataset of an actual motor vehicle insurance portfolio**, DOI
[`10.17632/5cxyb5fp4f.2`](https://data.mendeley.com/datasets/5cxyb5fp4f/2) (CC BY 4.0;
Segura-Gisbert, Lledó & Pavía 2024, *European Actuarial Journal*,
`doi:10.1007/s13385-024-00398-0`) -- and place the CSV at
`data/spanish_motor_insurance/Motor vehicle insurance data.csv`.

The portfolio contains **105,555 annual policy rows** covering **53,502 unique contracts** from a
Spanish non-life insurer observed from **November 2015 through November 2018**. Crucially:

- Legacy policies in the file originated as far back as **October 1980** (44.5% started before
  November 2015), while lapses were only recorded starting **2015-11-02**.
- Contracts bill either **annually** (`Payment = 0`) or **semiannually** (`Payment = 1`), and
  5.4% of contracts have a re-anchored renewal date (`Date_last_renewal` on a different month/day
  than `Date_start_contract`).

## 1. Load one row per contract (leakage-free)

Because the raw file has one row per policy annuity year, we sort chronologically and take each
contract's earliest observed row for baseline covariates (`Premium`, `driver_age`, `channel`,
`area_type`). Passing the raw multi-row table directly to `StudyDesign.from_event_dates` would be
refused by Tenure's duplicate-ID guard (FR-SD-7).

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tenure

raw = pd.read_csv(
    "data/spanish_motor_insurance/Motor vehicle insurance data.csv",
    sep=";",
    low_memory=False,
)
for col in ("Date_start_contract", "Date_last_renewal", "Date_lapse", "Date_birth"):
    raw[col] = pd.to_datetime(raw[col], dayfirst=True, errors="coerce")

raw["billing_cycle"] = np.where(raw["Payment"] == 1, "semiannual", "annual")
raw["channel"] = np.where(raw["Distribution_channel"] == 1, "broker", "agent")
raw["area_type"] = np.where(raw["Area"] == 1, "urban", "rural")
raw["driver_age"] = ((raw["Date_last_renewal"] - raw["Date_birth"]).dt.days / 365.25).round(1)

policies = (
    raw.sort_values(["ID", "Date_last_renewal"])
    .groupby("ID", as_index=False)
    .first()
)
SNAPSHOT = pd.Timestamp("2018-12-01")  # midnight after the 2018-11-30 portfolio snapshot
print(
    f"Contracts: {len(policies):,} | "
    f"starts: {policies['Date_start_contract'].min().date()} to "
    f"{policies['Date_start_contract'].max().date()} | "
    f"first lapse: {policies['Date_lapse'].min().date()}"
)
```

```text
Contracts: 53,502 | starts: 1980-10-25 to 2018-11-30 | first lapse: 2015-11-02
```

*(Note: setting `active_as_of="2018-12-01"` gives the 63 contracts initiated on `2018-11-30` one
day of observed follow-up; passing `"2018-11-30"` under delayed entry would rightly flag those 63
rows as zero-follow-up `entry == exit == 0`.)*

## 2. The naive design: `TNR006` and `TNR007` fire on real data

First, load the portfolio the way an ordinary survival notebook would -- with signup dates, lapse
dates, and a snapshot date, but without declaring when lapse recording began or how contracts bill:

```python
naive = tenure.StudyDesign.from_event_dates(
    policies,
    id_col="ID",
    origin_col="Date_start_contract",
    churn_date_col="Date_lapse",
    active_as_of=SNAPSHOT,
    group_cols=["billing_cycle"],
    covariate_cols=["channel", "area_type", "Premium", "driver_age"],
)
rep_naive = tenure.audit(naive)
for r in rep_naive.warnings:
    print(f"[{r.check_id}:WARN] {r.message}")
```

```text
[TNR006:WARN] No churn is recorded before 2015-11-02, yet 23836 customers were active earlier. At
the churn rates seen from that date on, about 19,520 churns would be expected before it (chance of
none: < 1e-300). That is the footprint of churn records that begin around 2015-11-02: earlier
churners are missing, and retention/LTV is biased upward.
[TNR007:WARN] Churn clusters strongly on periodic renewal boundaries: 17751/19846 churns (89.4%)
fall within +/-2 days of a monthly anniversary vs. 16.4% expected from observed exposure (5.45x
lift, p=< 1e-300). Pooling fixed-cycle subscribers into a smooth continuous-time model can miss
renewal spikes and distort upfront LTV.
```

Both warnings come straight out of real production data:

1. **`TNR006` pinpoints the real 35-year window cut to the exact day (`2015-11-02`)**: 23,836
   legacy contracts started before `2015-11-02` with zero recorded lapses in the pre-window years,
   where ~19,520 lapses would have been expected.
2. **`TNR007` catches real renewal-boundary clustering**: 89.4% of lapses fall within ±2 days of a
   monthly multiple vs. 16.4% expected under smooth continuous-time exposure (5.45× lift).

## 3. Fix both in the `StudyDesign` -- every audit check passes

Now supply the two facts the audit asked for:

- `event_observed_from="2015-11-01"` (the day before the first recorded lapse on `2015-11-02`, so
  the 72 contracts that lapsed on `2015-11-02` remain inside the left-open risk set `(entry, exit]`)
  and `analysis_start="2015-11-01"`.
- `billing_cycle_col="billing_cycle"` and `cycle_anchor_col="Date_last_renewal"` (preserving the
  true renewal phase of the 5.4% re-anchored contracts).

```python
WINDOW_START = pd.Timestamp("2015-11-01")  # day before first recorded lapse (2015-11-02)
corrected = tenure.StudyDesign.from_event_dates(
    policies,
    id_col="ID",
    origin_col="Date_start_contract",
    churn_date_col="Date_lapse",
    active_as_of=SNAPSHOT,
    analysis_start=WINDOW_START,
    event_observed_from=WINDOW_START,
    billing_cycle_col="billing_cycle",
    cycle_anchor_col="Date_last_renewal",
    group_cols=["billing_cycle"],
    covariate_cols=["billing_cycle", "channel", "area_type", "Premium", "driver_age"],
)
rep_corr = tenure.audit(corrected)
print([f"{r.check_id}:{r.status.name}" for r in rep_corr.results])
tnr7 = next(r for r in rep_corr.results if r.check_id == "TNR007")
print(tnr7.message)
```

```text
['TNR001:PASS', 'TNR002:PASS', 'TNR004:PASS', 'TNR006:PASS', 'TNR007:PASS']
Declared billing schedule alignment looks consistent across 104,738 observed renewal
opportunities: 18448/19846 churns (93.0%) fall within +/-3 days of a scheduled renewal and 1398
(7.0%) occur off-cycle.
```

Every applicable check now passes: **93.0%** of all 19,846 lapses land within ±3 days of a
scheduled annual or semiannual renewal (up from 88.9% when `cycle_anchor_col` is omitted), and
**7.0%** (1,398 contracts) cancel off-cycle mid-term.

## 4. How big is the real-world survivorship bias?

Compare naive Kaplan-Meier against delayed-entry-corrected Kaplan-Meier across all 53,502
contracts, plus 5-year pro-rated LTV at the portfolio's mean annual premium (€315/year):

```python
km_naive = tenure.KaplanMeier().fit(naive, by="billing_cycle")
km_corr = tenure.KaplanMeier().fit(corrected, by="billing_cycle")

horizons = [365.25, 1095.75, 1826.25, 3652.5]
ret_n = tenure.retention_at(km_naive, horizons).set_index(["group", "horizon"])["retention"]
ret_c = tenure.retention_at(km_corr, horizons).set_index(["group", "horizon"])["retention"]
print(
    pd.DataFrame({"naive": ret_n, "corrected": ret_c, "bias_pp": (ret_n - ret_c) * 100.0}).round(3)
)

ltv_n = tenure.survival_weighted_ltv(
    km_naive, horizon=1826.25, period_margin=315.0, period="year"
).set_index("group")["ltv"]
ltv_c = tenure.survival_weighted_ltv(
    km_corr, horizon=1826.25, period_margin=315.0, period="year"
).set_index("group")["ltv"]
print(
    pd.DataFrame(
        {
            "naive_5y_eur": ltv_n,
            "corrected_5y_eur": ltv_c,
            "overstatement_pct": (ltv_n / ltv_c - 1.0) * 100.0,
        }
    ).round(1)
)
```

```text
                    naive  corrected  bias_pp
group      horizon
annual     365.25   0.902      0.824    7.779
           1095.75  0.734      0.533   20.103
           1826.25  0.567      0.276   29.114
           3652.50  0.400      0.114   28.575
semiannual 365.25   0.840      0.760    7.961
           1095.75  0.578      0.415   16.297
           1826.25  0.385      0.189   19.634
           3652.50  0.218      0.069   14.906

            naive_5y_eur  corrected_5y_eur  overstatement_pct
group
annual            1214.0             949.5               27.8
semiannual        1021.0             812.5               25.7
```

Ignoring left truncation on this real portfolio **more than doubles estimated 5-year retention**
(`56.7%` vs. `27.6%` for annual policies; `38.5%` vs. `18.9%` for semiannual), **triples 10-year
retention** (`40.0%` vs. `11.4%`), and inflates 5-year LTV by **+26–28%** (+€209 to +€265 per
policy).

## 5. Discrete-time renewal modeling, upfront LTV, and out-of-time validation

On the 29,701 new contracts initiated inside the observation window (`2015-11-01` onward, 0–36
months of tenure), we fit `DiscreteHazard` to separate renewal-boundary spikes from the 7%
off-cycle churn, compare pro-rated vs. upfront 3-year cohort LTV, and benchmark against a
cadence-stratified `CoxPH` on an out-of-time holdout (`cutoff="2017-12-01"`):

```python
new_pol = policies[policies["Date_start_contract"] >= WINDOW_START].copy()
d_new = tenure.StudyDesign.from_event_dates(
    new_pol,
    id_col="ID",
    origin_col="Date_start_contract",
    churn_date_col="Date_lapse",
    active_as_of=SNAPSHOT,
    analysis_start=WINDOW_START,
    includes_pre_entry_churners=True,
    billing_cycle_col="billing_cycle",
    group_cols=["billing_cycle"],
    covariate_cols=["billing_cycle", "channel", "area_type", "Premium", "driver_age"],
)
dh = tenure.DiscreteHazard(link="cloglog", baseline="period", penalizer=0.01).fit(d_new)
terms = dh.summary[~dh.summary["covariate"].str.startswith("period_")][
    ["covariate", "coef", "exp_coef", "p_value"]
]
print(terms.to_string(index=False))

med_prem = float(new_pol["Premium"].median())
med_age = float(new_pol["driver_age"].median())
profiles = pd.DataFrame(
    [
        {
            "billing_cycle": "annual",
            "channel": "agent",
            "area_type": "rural",
            "Premium": med_prem,
            "driver_age": med_age,
        },
        {
            "billing_cycle": "semiannual",
            "channel": "agent",
            "area_type": "rural",
            "Premium": med_prem,
            "driver_age": med_age,
        },
    ],
    index=["annual", "semiannual"],
)
sf_dh = dh.predict_survival(profiles, origin="2016-01-01")
ltv_pro = tenure.survival_weighted_ltv(
    sf_dh,
    horizon=1096.0,
    period_margin=med_prem / 12.0,
    period="month",
    discount_rate=0.004,
    billing_timing="prorated",
    min_at_risk=1,
).set_index("group")["ltv"]
ltv_up = tenure.survival_weighted_ltv(
    sf_dh,
    horizon=1096.0,
    period_margin=med_prem / 12.0,
    period="month",
    discount_rate=0.004,
    billing_timing="upfront",
    min_at_risk=1,
).set_index("group")["ltv"]
print(
    pd.DataFrame(
        {"prorated_3y_eur": ltv_pro, "upfront_3y_eur": ltv_up, "diff_eur": ltv_up - ltv_pro}
    ).round(2)
)
```

```text
                                 covariate      coef  exp_coef      p_value
                         is_renewal_period  4.451841 85.784754 0.000000e+00
                  billing_cycle_semiannual  0.130958  1.139920 9.631483e-02
is_renewal_period:billing_cycle_semiannual -0.294796  0.744684 4.742602e-04
                            channel_broker  0.245644  1.278445 7.972874e-23
                           area_type_urban  0.083361  1.086935 2.407159e-03
                                   Premium  0.000382  1.000382 5.033284e-06
                                driver_age -0.007767  0.992263 1.246162e-15

            prorated_3y_eur  upfront_3y_eur  diff_eur
group
annual               634.78          652.59     17.81
semiannual           582.20          589.92      7.72
```

The model recovers clean actuarial effects alongside the **85.8× renewal-boundary hazard spike**:
broker-acquired policies lapse 28% faster than agent policies (`p = 8e-23`), urban policies lapse
9% faster, higher-premium policies shop around more, and older drivers retain better. Collecting
annual premiums non-refundably upfront adds €17.81 over pro-rated accrual at the median €281/year
premium (vs. +€7.72 for semiannual).

On a deterministic 5,000-contract out-of-time holdout (`cutoff="2017-12-01"`, 1-year test window),
`DiscreteHazard(baseline="log_period")` slightly improves out-of-time Integrated Brier Score over
a cadence-stratified `CoxPH(strata=["billing_cycle"])` while matching rank discrimination:

```python
sample_5k = new_pol.sample(n=5000, random_state=42)
d_5k = tenure.StudyDesign.from_event_dates(
    sample_5k,
    id_col="ID",
    origin_col="Date_start_contract",
    churn_date_col="Date_lapse",
    active_as_of=SNAPSHOT,
    analysis_start=WINDOW_START,
    includes_pre_entry_churners=True,
    billing_cycle_col="billing_cycle",
    covariate_cols=["billing_cycle", "channel", "area_type", "Premium", "driver_age"],
)
train, test = tenure.temporal_holdout(d_5k, cutoff="2017-12-01")
dh_oot = tenure.DiscreteHazard(link="cloglog", baseline="log_period", penalizer=0.01).fit(train)
cox_oot = tenure.CoxPH(strata=["billing_cycle"], penalizer=0.01).fit(train)
eval_times = [90.0, 180.0, 270.0, 360.0]
ibs_dh = tenure.integrated_brier(dh_oot, test, eval_times)
ibs_cox = tenure.integrated_brier(cox_oot, test, eval_times)
c_dh = tenure.concordance(dh_oot, test, horizon=360.0)
c_cox = tenure.concordance(cox_oot, test)
print(
    f"Out-of-time IBS (90..360d): DiscreteHazard={ibs_dh.estimate:.4f} "
    f"vs Stratified Cox={ibs_cox.estimate:.4f}"
)
print(
    f"Out-of-time C-index (360d): DiscreteHazard={c_dh.estimate:.4f} "
    f"vs Stratified Cox={c_cox.estimate:.4f}"
)
```

```text
Out-of-time IBS (90..360d): DiscreteHazard=0.1179 vs Stratified Cox=0.1183
Out-of-time C-index (360d): DiscreteHazard=0.5471 vs Stratified Cox=0.5520
```

## 6. Visualizing both effects side by side

```python
km_new = tenure.KaplanMeier().fit(d_new, by="billing_cycle")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

# Left: Naive vs. delayed-entry KM (0-10 years across all 53,502 contracts)
t_yr = np.linspace(0.0, 3652.5, 400)
for cyc, color in [("annual", "#0f766e"), ("semiannual", "#d97706")]:
    s_n = km_naive.survival_at(t_yr, group=cyc)["survival"].to_numpy()
    s_c = km_corr.survival_at(t_yr, group=cyc)["survival"].to_numpy()
    ax1.step(
        t_yr / 365.25,
        s_n,
        where="post",
        linestyle="--",
        color=color,
        alpha=0.65,
        linewidth=1.8,
        label=f"{cyc} (naive)",
    )
    ax1.step(
        t_yr / 365.25,
        s_c,
        where="post",
        color=color,
        linewidth=2.2,
        label=f"{cyc} (delayed-entry)",
    )
ax1.set_title("Real-world survivorship bias (53,502 contracts)")
ax1.set_xlabel("Contract tenure (years)")
ax1.set_ylabel("Survival probability S(t)")
ax1.set_ylim(0.0, 1.03)
ax1.grid(alpha=0.25)
ax1.legend(frameon=False, fontsize=9)

# Right: New-entrants renewal step jumps (KM vs. DiscreteHazard, 0-36 months)
t_3y = np.linspace(0.0, 1096.0, 366)
for cyc, color in [("annual", "#0f766e"), ("semiannual", "#d97706")]:
    s_km = km_new.survival_at(t_3y, group=cyc)["survival"].to_numpy()
    s_dh = sf_dh.survival_at(t_3y, group=cyc)["survival"].to_numpy()
    ax2.step(
        t_3y / 30.4375,
        s_km,
        where="post",
        color=color,
        alpha=0.45,
        linewidth=2.4,
        label=f"{cyc} KM",
    )
    ax2.step(
        t_3y / 30.4375,
        s_dh,
        where="post",
        color=color,
        linewidth=1.6,
        label=f"{cyc} DiscreteHazard",
    )
ax2.set_title("Renewal spikes on new entrants (29,701 contracts)")
ax2.set_xlabel("Contract tenure (months)")
ax2.set_ylabel("Survival probability S(t)")
ax2.set_xticks([0, 6, 12, 18, 24, 30, 36])
ax2.set_ylim(0.35, 1.03)
ax2.grid(alpha=0.25)
ax2.legend(frameon=False, fontsize=9)

fig.tight_layout()
```

![Naive vs. delayed-entry survival bias and renewal step curves on the Spanish motor insurance portfolio](img/spanish-motor-insurance-fig1.png)

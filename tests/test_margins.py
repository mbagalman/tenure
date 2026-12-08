"""Margin schedules (T-02): intro pricing, plan prices, per-customer prices, planned price changes.

Oracles do not share code with the implementation: hand-computed step-curve areas, a closed-form
exponential evaluated by intersecting forward and tenure periods directly, linearity, and the
cohort-vs-residual identity at tenure 0.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from lifelines import ExponentialFitter

import tenure
from tenure.estimators.survival import GroupCurve, SurvivalFunction
from tenure.exceptions import TenureValidationError

SNAPSHOT = pd.Timestamp("2026-05-31")
WEEK = 7.0


def _hand_curve(groups=("overall",)) -> SurvivalFunction:
    curve = GroupCurve(
        times=np.array([0.0, 10.0, 20.0, 30.0]),
        survival=np.array([1.0, 0.8, 0.5, 0.4]),
        ci_lower=np.array([1.0, 0.8, 0.5, 0.4]),
        ci_upper=np.array([1.0, 0.8, 0.5, 0.4]),
        median=25.0,
        risk_times=np.array([0.0, 10.0, 20.0, 30.0]),
        n_at_risk=np.array([100.0, 80.0, 50.0, 40.0]),
        last_event_time=30.0,
    )
    return SurvivalFunction(dict.fromkeys(groups, curve), time_unit="day")


def _actives(tenures, plans=None):
    """Customers active at the snapshot, at the given tenures (days)."""
    df = pd.DataFrame(
        {
            "id": [f"a{i}" for i in range(len(tenures))],
            "signup": SNAPSHOT - pd.to_timedelta(np.asarray(tenures, float), unit="D"),
            "churn": pd.NaT,
            "plan": plans if plans is not None else ["basic"] * len(tenures),
        }
    )
    return tenure.StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="signup",
        churn_date_col="churn",
        active_as_of=SNAPSHOT,
        group_cols=["plan"],
    )


# --- cohort LTV ----------------------------------------------------------------------------------


def test_cohort_schedule_hand_computed():
    # Weekly margins 1, 2, then 3 for good; weekly discount 10%; 3 weeks.
    ltv = tenure.survival_weighted_ltv(
        _hand_curve(),
        period_margin=[1.0, 2.0, 3.0],
        horizon=21.0,
        period="week",
        discount_rate=0.1,
    )["ltv"].iloc[0]
    week0 = 7 * 1.0 * 1.0  # area [0,7] = 7, margin 1
    week1 = (3 * 1.0 + 4 * 0.8) * 2.0 / 1.1  # area [7,14] = 6.2, margin 2
    week2 = (6 * 0.8 + 1 * 0.5) * 3.0 / 1.1**2  # area [14,21] = 5.3, margin 3
    assert ltv == pytest.approx((week0 + week1 + week2) / WEEK, rel=1e-12)


def test_cohort_schedule_last_value_continues_and_flat_forms_agree():
    sf = _hand_curve()
    kwargs = {"horizon": 28.0, "period": "week", "discount_rate": 0.05}
    flat = tenure.survival_weighted_ltv(sf, period_margin=4.0, **kwargs)["ltv"].iloc[0]
    one = tenure.survival_weighted_ltv(sf, period_margin=[4.0], **kwargs)["ltv"].iloc[0]
    padded = tenure.survival_weighted_ltv(sf, period_margin=[4.0] * 9, **kwargs)["ltv"].iloc[0]
    assert flat == one == padded  # bit-identical: same arithmetic
    intro = tenure.survival_weighted_ltv(sf, period_margin=[1.0, 4.0], **kwargs)["ltv"].iloc[0]
    # Only week 0 differs (margin 1 instead of 4): area [0,7] = 7.
    assert flat - intro == pytest.approx(3.0 * 7.0 / WEEK, rel=1e-12)


def test_cohort_mapping_by_group():
    sf = _hand_curve(groups=("basic", "premium"))
    kwargs = {"horizon": 21.0, "period": "week"}
    by_group = tenure.survival_weighted_ltv(
        sf, period_margin={"basic": 2.0, "premium": [3.0, 5.0]}, **kwargs
    ).set_index("group")["ltv"]
    basic = tenure.survival_weighted_ltv(sf, period_margin=2.0, **kwargs)
    premium = tenure.survival_weighted_ltv(sf, period_margin=[3.0, 5.0], **kwargs)
    assert by_group["basic"] == basic.set_index("group")["ltv"]["basic"]
    assert by_group["premium"] == premium.set_index("group")["ltv"]["premium"]


@pytest.mark.parametrize(
    ("margin", "match"),
    [
        ({"basic": 2.0}, "no entry for"),
        ([], "non-empty"),
        ([1.0, float("nan")], "finite"),
        ("12", "number or a sequence"),
        ([[1.0, 2.0]], "flat sequence"),
        (pd.Series([1.0], index=["a0"]), "only applies to residual_ltv"),
    ],
)
def test_cohort_rejects_bad_margins(margin, match):
    with pytest.raises(TenureValidationError, match=match):
        tenure.survival_weighted_ltv(
            _hand_curve(groups=("basic", "premium")), period_margin=margin, horizon=7.0
        )


def test_summary_records_margin_spec():
    sf = _hand_curve()
    report = tenure.summarize(sf, period_margin=[1.0, 4.0], ltv_horizon=21.0, horizons=[7])
    assert report.metadata["period_margin"] == "schedule (2 periods, then 4)"
    assert tenure.summarize(sf, period_margin=4, ltv_horizon=21.0).metadata["period_margin"] == 4.0


# --- residual LTV --------------------------------------------------------------------------------


def test_residual_tenure_clock_hand_computed():
    # t0 = 5 days, weekly margins [1, 2]: the intro week ends at tenure 7 -- two days from now.
    design = _actives([5.0, 15.0])
    result = tenure.residual_ltv(
        _hand_curve(),
        design,
        period_margin=[1.0, 2.0],
        horizon=14.0,
        period="week",
        discount_rate=0.1,
    ).table.set_index("id")["residual_ltv"]
    # Forward week 0 = [5,12]: [5,7] area 2 x 1 ; [7,10] area 3 x 2 ; [10,12] area 1.6 x 2.
    # Forward week 1 = [12,19]: area 5.6 x 2, discounted once.  S(5) = 1.
    assert result["a0"] == pytest.approx((2.0 + 6.0 + 3.2 + 11.2 / 1.1) / WEEK, rel=1e-12)
    # t0 = 15 is past the intro week: full margin 2 throughout. [15,22] = 5.0, [22,29] = 3.5.
    assert result["a1"] == pytest.approx(2.0 * (5.0 + 3.5 / 1.1) / WEEK / 0.8, rel=1e-12)


def test_residual_forward_clock_hand_computed():
    # The same [1, 2] read as a price change one week from today, for everyone.
    design = _actives([5.0, 15.0])
    result = tenure.residual_ltv(
        _hand_curve(),
        design,
        period_margin=[1.0, 2.0],
        horizon=14.0,
        period="week",
        discount_rate=0.1,
        margin_clock="forward",
    )
    values = result.table.set_index("id")["residual_ltv"]
    assert values["a0"] == pytest.approx((6.6 * 1.0 + 5.6 * 2.0 / 1.1) / WEEK, rel=1e-12)
    assert values["a1"] == pytest.approx((5.0 * 1.0 + 3.5 * 2.0 / 1.1) / WEEK / 0.8, rel=1e-12)
    assert result.metadata["margin_clock"] == "forward"


def test_residual_at_tenure_zero_equals_cohort_with_schedule():
    sf = _hand_curve()
    margin = [1.0, 2.5, 3.0]
    kwargs = {"horizon": 21.0, "period": "week", "discount_rate": 0.1}
    residual = tenure.residual_ltv(sf, _actives([0.0]), period_margin=margin, **kwargs)
    cohort = tenure.survival_weighted_ltv(sf, period_margin=margin, **kwargs)
    assert residual.table["residual_ltv"].iloc[0] == pytest.approx(cohort["ltv"].iloc[0], rel=1e-12)


def _exponential_design(n=1500, scale=150.0, seed=9):
    rng = np.random.default_rng(seed)
    age = rng.uniform(0, 400, n)
    signup = SNAPSHOT - pd.to_timedelta(age, unit="D")
    churn_after = rng.exponential(scale, n)
    churn = pd.Series(signup + pd.to_timedelta(churn_after, unit="D")).where(churn_after < age)
    df = pd.DataFrame({"id": np.arange(n), "signup": signup, "churn": churn})
    return tenure.StudyDesign.from_event_dates(
        df, id_col="id", origin_col="signup", churn_date_col="churn", active_as_of=SNAPSHOT
    )


@pytest.mark.parametrize("clock", ["tenure", "forward"])
def test_residual_schedule_matches_exponential_closed_form(clock):
    design = _exponential_design()
    para = tenure.ParametricSurvival("exponential").fit(design)
    table = design.derive()
    theta = float(ExponentialFitter().fit(table["exit_tenure"], table["event"]).lambda_)
    margin, length, horizon, d = [4.99, 4.99, 4.99, 11.99, 13.99], 30.4375, 200.0, 0.01

    def oracle(t0):
        # Intersect every forward period k with every schedule period j directly.
        total = 0.0
        for k in range(math.ceil(horizon / length)):
            f_lo, f_hi = t0 + k * length, min(t0 + (k + 1) * length, t0 + horizon)
            for j, m in enumerate(margin):
                last = j == len(margin) - 1
                if clock == "tenure":
                    s_lo, s_hi = j * length, math.inf if last else (j + 1) * length
                else:
                    s_lo = t0 + j * length
                    s_hi = math.inf if last else t0 + (j + 1) * length
                a, b = max(f_lo, s_lo), min(f_hi, s_hi)
                if b > a:
                    area = theta * (math.exp(-a / theta) - math.exp(-b / theta))
                    total += m * area * (1.0 + d) ** (-k)
        return total / length / math.exp(-t0 / theta)

    result = tenure.residual_ltv(
        para, design, period_margin=margin, horizon=horizon, discount_rate=d, margin_clock=clock
    ).table.sample(40, random_state=2)
    for t0, got in zip(result["current_tenure"], result["residual_ltv"], strict=True):
        assert got == pytest.approx(oracle(t0), rel=1e-8)
    if clock == "tenure":  # an intro-priced customer is worth less than one past the intro
        assert result["current_tenure"].min() < 3 * length < result["current_tenure"].max()


def test_residual_per_customer_series_is_linear():
    design = _exponential_design(seed=4)
    para = tenure.ParametricSurvival("weibull").fit(design)
    unit = tenure.residual_ltv(para, design, period_margin=1.0, horizon=180.0)
    ids = unit.table["id"]
    prices = pd.Series(np.random.default_rng(0).uniform(5, 20, len(ids)), index=ids)
    shuffled = prices.sample(frac=1.0, random_state=1)  # order must not matter
    priced = tenure.residual_ltv(para, design, period_margin=shuffled, horizon=180.0)
    np.testing.assert_allclose(
        priced.table["residual_ltv"], unit.table["residual_ltv"] * prices.to_numpy(), rtol=1e-12
    )
    assert priced.metadata["period_margin"] == "per customer"


def test_residual_cox_plan_prices_via_series():
    df = tenure.load_svod_demo(with_left_truncation=False)
    design = tenure.StudyDesign.from_event_dates(
        df,
        id_col="customer_id",
        origin_col="signup_date",
        churn_date_col="churn_date",
        active_as_of="2026-05-31",
        covariate_cols=["plan", "channel"],
    )
    cox = tenure.CoxPH().fit(design)
    plan_price = {"basic": 7.99, "standard": 11.99, "premium": 15.99}
    prices = df.set_index("customer_id")["plan"].map(plan_price)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        unit = tenure.residual_ltv(cox, period_margin=1.0, horizon=90.0).table
        priced = tenure.residual_ltv(cox, period_margin=prices, horizon=90.0).table
    expected = unit["residual_ltv"] * unit["id"].map(prices).to_numpy()
    np.testing.assert_allclose(priced["residual_ltv"], expected, rtol=1e-12)
    with pytest.raises(TenureValidationError, match="no groups"):
        tenure.residual_ltv(cox, period_margin=plan_price, horizon=90.0)


def test_residual_mapping_by_group():
    design = _actives([2.0, 9.0, 16.0, 3.0], plans=["basic", "premium", "premium", "basic"])
    sf = _hand_curve(groups=("basic", "premium"))
    kwargs = {"horizon": 14.0, "period": "week", "by": "plan"}
    mixed = tenure.residual_ltv(
        sf, design, period_margin={"basic": 2.0, "premium": [5.0, 9.0]}, **kwargs
    ).table.set_index("id")["residual_ltv"]
    basic = tenure.residual_ltv(sf, design, period_margin=2.0, **kwargs).table
    premium = tenure.residual_ltv(sf, design, period_margin=[5.0, 9.0], **kwargs).table
    for frame, plan in ((basic, "basic"), (premium, "premium")):
        rows = frame[frame["group"] == plan].set_index("id")["residual_ltv"]
        for cid, value in rows.items():
            assert mixed[cid] == value


def test_residual_rejects_bad_margins():
    design = _actives([2.0, 9.0])
    sf = _hand_curve()
    with pytest.raises(TenureValidationError, match="no margin for 1"):
        tenure.residual_ltv(sf, design, period_margin=pd.Series([3.0], index=["a0"]), horizon=7.0)
    with pytest.raises(TenureValidationError, match="duplicates"):
        dup = pd.Series([3.0, 3.0, 4.0], index=["a0", "a0", "a1"])
        tenure.residual_ltv(sf, design, period_margin=dup, horizon=7.0)
    with pytest.raises(TenureValidationError, match="finite"):
        nan = pd.Series([3.0, float("inf")], index=["a0", "a1"])
        tenure.residual_ltv(sf, design, period_margin=nan, horizon=7.0)
    with pytest.raises(TenureValidationError, match="margin_clock"):
        tenure.residual_ltv(sf, design, period_margin=1.0, horizon=7.0, margin_clock="calendar")

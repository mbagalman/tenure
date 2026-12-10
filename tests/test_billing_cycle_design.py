"""T-18 tests: billing-cycle metadata, renewal anchors, calendar arithmetic, and propagation.

Pins the DB-1..DB-3 and Canonical Renewal-Timestamp Rule contracts in
``docs/discrete-billing-plan.md`` across single-spell, status, and interval designs, plus
``temporal_holdout``, ``landmark``, and ``panel_folds``.
"""

from __future__ import annotations

import pandas as pd
import pytest

import tenure
from tenure import StudyDesign, TenureValidationError, landmark, panel_folds, temporal_holdout
from tenure._billing import (
    add_calendar_months,
    next_renewal_after,
    renewal_dates_in_window,
)
from tenure._frame import CYCLE_ANCHOR

# --- 1. Calendar renewal-schedule arithmetic (month-end, leap-day, exact-on-renewal) -----------


def test_add_calendar_months_clamps_month_end_and_leap_day():
    # Jan 31 stepped from the original anchor preserves day 31 whenever the target month has 31 days
    jan31 = pd.Timestamp("2024-01-31")
    assert add_calendar_months(jan31, 1) == pd.Timestamp("2024-02-29")  # 2024 leap year
    assert add_calendar_months(jan31, 2) == pd.Timestamp("2024-03-31")  # back to 31, not 29
    assert add_calendar_months(jan31, 3) == pd.Timestamp("2024-04-30")
    assert add_calendar_months(jan31, 13) == pd.Timestamp("2025-02-28")  # 2025 non-leap year

    # Feb 29 annual: clamps to Feb 28 on non-leap years, returns to Feb 29 on next leap year
    leap = pd.Timestamp("2024-02-29")
    assert add_calendar_months(leap, 12) == pd.Timestamp("2025-02-28")
    assert add_calendar_months(leap, 24) == pd.Timestamp("2026-02-28")
    assert add_calendar_months(leap, 48) == pd.Timestamp("2028-02-29")
    # Stepping backward (e.g. from a future next_renewal_date)
    assert add_calendar_months(pd.Timestamp("2025-01-31"), -11) == pd.Timestamp("2024-02-29")


def test_renewal_dates_in_window_obeys_canonical_boundary_rule():
    # Default window (entry, exit]: signup is NOT a renewal; exit == renewal IS included.
    anchor = pd.Timestamp("2024-01-31")
    got = renewal_dates_in_window(
        anchor,
        cycle_months=1,
        window_start=pd.Timestamp("2024-01-31"),
        window_end=pd.Timestamp("2024-04-30"),
    )
    assert got == [
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-31"),
        pd.Timestamp("2024-04-30"),
    ]

    # Exact-on-renewal cadence switch at 2024-04-30: zero double-counting across adjacent intervals.
    # Interval 1 (monthly, ends 2024-04-30) includes 2024-04-30;
    # Interval 2 (annual, starts & re-anchors at 2024-04-30) excludes 2024-04-30.
    int2 = renewal_dates_in_window(
        pd.Timestamp("2024-04-30"),
        cycle_months=12,
        window_start=pd.Timestamp("2024-04-30"),
        window_end=pd.Timestamp("2025-05-01"),
    )
    assert int2 == [pd.Timestamp("2025-04-30")]

    # Future anchor (next_renewal_date) generates the exact same renewal lattice in the window.
    future_anchor = pd.Timestamp("2026-01-15")
    past_anchor = pd.Timestamp("2023-01-15")
    w0, w1 = pd.Timestamp("2023-06-01"), pd.Timestamp("2025-06-01")
    assert renewal_dates_in_window(future_anchor, 12, w0, w1) == renewal_dates_in_window(
        past_anchor, 12, w0, w1
    )
    assert renewal_dates_in_window(future_anchor, 12, w0, w1) == [
        pd.Timestamp("2024-01-15"),
        pd.Timestamp("2025-01-15"),
    ]


def test_next_renewal_after_excludes_already_collected_snapshot():
    anchor = pd.Timestamp("2024-01-31")
    # If as_of lands EXACTLY on a renewal date (2024-04-30), that renewal is already collected;
    # the next future renewal is strictly after as_of (2024-05-31).
    assert next_renewal_after(anchor, 1, pd.Timestamp("2024-04-30")) == pd.Timestamp("2024-05-31")
    assert next_renewal_after(anchor, 1, pd.Timestamp("2024-04-29")) == pd.Timestamp("2024-04-30")
    assert next_renewal_after(
        pd.Timestamp("2024-02-29"), 12, pd.Timestamp("2025-02-28")
    ) == pd.Timestamp("2026-02-28")


def test_calendar_helpers_preserve_timezone():
    anchor = pd.Timestamp("2024-01-31", tz="UTC")
    r = add_calendar_months(anchor, 1)
    assert r == pd.Timestamp("2024-02-29", tz="UTC")
    dates = renewal_dates_in_window(anchor, 1, anchor, pd.Timestamp("2024-03-31", tz="UTC"))
    assert dates == [pd.Timestamp("2024-02-29", tz="UTC"), pd.Timestamp("2024-03-31", tz="UTC")]


# --- 2. StudyDesign ingestion (event_dates, status, intervals) ---------------------------------


def test_single_spell_event_dates_and_status_accept_billing_cycles():
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "signup": ["2024-01-15", "2024-01-31", "2024-02-29", "2024-03-01"],
            "churn": ["2024-04-15", None, "2025-02-28", None],
            "cycle": ["Monthly", "quarterly", "ANNUAL", "Semiannual"],
            "tier": ["basic", "pro", "pro", "basic"],
        }
    )
    d = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="signup",
        churn_date_col="churn",
        active_as_of="2025-06-01",
        group_cols=["cycle"],
        covariate_cols=["cycle", "tier"],
        billing_cycle_col="cycle",
    )
    assert d.billing_cycle_col == "cycle"
    assert d.cycle_anchor_col == CYCLE_ANCHOR
    assert d.cycle_months == {"Monthly": 1, "quarterly": 3, "ANNUAL": 12, "Semiannual": 6}
    # Raw casing preserved in canonical so group_cols / covariate_cols / period_margin keep working
    assert d.canonical["cycle"].tolist() == ["Monthly", "quarterly", "ANNUAL", "Semiannual"]
    # Default anchor on single-spell designs equals origin
    assert (d.canonical[CYCLE_ANCHOR] == d.canonical["origin"]).all()
    # Downstream KM and audit work seamlessly
    tenure.audit(d)
    km = tenure.KaplanMeier().fit(d, by="cycle")
    assert set(km.survival_.groups) == {"Monthly", "quarterly", "ANNUAL", "Semiannual"}

    # Status schema with explicit cycle_anchor_col (e.g. delayed entrant whose anchor != origin)
    sdf = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "signup": ["2023-01-15", "2024-01-01", "2024-01-01"],
            "exit": ["2024-06-01", "2024-06-01", "2024-03-01"],
            "status": ["active", "active", "upgrade"],
            "cycle": ["annual", "monthly", "monthly"],
            "anchor": ["2023-07-01", "2024-01-01", "2024-01-01"],
        }
    )
    sd = StudyDesign.from_status(
        sdf,
        id_col="id",
        origin_col="signup",
        exit_col="exit",
        status_col="status",
        status_map={"active": "censored", "upgrade": "exclude"},
        active_as_of="2024-06-01",
        billing_cycle_col="cycle",
        cycle_anchor_col="anchor",
    )
    assert sd.n == 2
    assert sd.cycle_anchor_col == "anchor"
    tbl = sd.derive().set_index("id")
    assert tbl.loc["a", "anchor"] == pd.Timestamp("2023-07-01")
    assert tbl.loc["b", "anchor"] == pd.Timestamp("2024-01-01")


def test_custom_cycle_lengths_and_validation_errors():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "o": ["2024-01-01", "2024-01-01"],
            "c": [None, "2024-05-01"],
            "cyc": ["M", "bi"],
            "anc": ["2024-01-01", "2024-01-01"],
        }
    )
    d = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="o",
        churn_date_col="c",
        active_as_of="2024-06-01",
        billing_cycle_col="cyc",
        cycle_lengths={"M": 1, "bi": 2},
    )
    assert d.cycle_months == {"M": 1, "bi": 2}

    # Unknown cycle label raises
    with pytest.raises(TenureValidationError, match="Unknown billing cycle"):
        StudyDesign.from_event_dates(
            df,
            id_col="id",
            origin_col="o",
            churn_date_col="c",
            active_as_of="2024-06-01",
            billing_cycle_col="cyc",
        )

    # cycle_anchor_col / cycle_lengths without billing_cycle_col raise
    with pytest.raises(TenureValidationError, match="cycle_anchor_col requires billing_cycle_col"):
        StudyDesign.from_event_dates(
            df,
            id_col="id",
            origin_col="o",
            churn_date_col="c",
            active_as_of="2024-06-01",
            cycle_anchor_col="anc",
        )
    with pytest.raises(TenureValidationError, match="cycle_lengths requires billing_cycle_col"):
        StudyDesign.from_event_dates(
            df,
            id_col="id",
            origin_col="o",
            churn_date_col="c",
            active_as_of="2024-06-01",
            cycle_lengths={"M": 1},
        )

    # Null billing cycle raises
    bad_cyc = df.copy()
    bad_cyc.loc[0, "cyc"] = None
    with pytest.raises(TenureValidationError, match="null value in billing_cycle_col"):
        StudyDesign.from_event_dates(
            bad_cyc,
            id_col="id",
            origin_col="o",
            churn_date_col="c",
            active_as_of="2024-06-01",
            billing_cycle_col="cyc",
            cycle_lengths={"M": 1, "bi": 2},
        )

    # Null explicit cycle_anchor_col raises
    bad_anc = df.copy()
    bad_anc.loc[1, "anc"] = None
    with pytest.raises(TenureValidationError, match="missing 'anc' date"):
        StudyDesign.from_event_dates(
            bad_anc,
            id_col="id",
            origin_col="o",
            churn_date_col="c",
            active_as_of="2024-06-01",
            billing_cycle_col="cyc",
            cycle_anchor_col="anc",
            cycle_lengths={"M": 1, "bi": 2},
        )

    # Invalid cycle_lengths value raises
    for bad_len in (0, -3, 1.5, True):
        with pytest.raises(TenureValidationError, match="positive integer"):
            StudyDesign.from_event_dates(
                df,
                id_col="id",
                origin_col="o",
                churn_date_col="c",
                active_as_of="2024-06-01",
                billing_cycle_col="cyc",
                cycle_lengths={"M": 1, "bi": bad_len},
            )


def test_interval_anchor_preserves_phase_on_non_cycle_change_and_resets_on_switch():
    # Feed intervals OUT OF ORDER to verify chronological anchor resolution + row-order retention:
    # - Cust A: monthly from 2024-01-15 -> changes seats on 2024-03-10 (anchor STAYS 2024-01-15)
    #   -> switches to annual on 2024-05-15 (anchor RESETS to 2024-05-15).
    # - Cust B: delayed-entry annual (origin 2023-06-01, first observed 2023-11-01) -> anchor is
    #   origin (2023-06-01), NOT first interval start.
    rows = [
        {
            "id": "A",
            "origin": "2024-01-15",
            "start": "2024-05-15",
            "end": "2025-06-01",
            "event": 0,
            "cycle": "annual",
            "seats": 10,
        },
        {
            "id": "B",
            "origin": "2023-06-01",
            "start": "2023-11-01",
            "end": "2024-07-01",
            "event": 1,
            "cycle": "annual",
            "seats": 5,
        },
        {
            "id": "A",
            "origin": "2024-01-15",
            "start": "2024-03-10",
            "end": "2024-05-15",
            "event": 0,
            "cycle": "monthly",
            "seats": 10,
        },
        {
            "id": "A",
            "origin": "2024-01-15",
            "start": "2024-01-15",
            "end": "2024-03-10",
            "event": 0,
            "cycle": "monthly",
            "seats": 5,
        },
    ]
    design = StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["seats"],
        billing_cycle_col="cycle",
    )
    tbl = design.derive()
    assert tbl["id"].tolist() == ["A", "B", "A", "A"]  # original row order preserved
    assert tbl[CYCLE_ANCHOR].tolist() == [
        pd.Timestamp("2024-05-15"),  # A row 3 (switched to annual -> reset)
        pd.Timestamp("2023-06-01"),  # B delayed entrant -> anchored at origin
        pd.Timestamp("2024-01-15"),  # A row 2 (only seats changed -> anchor preserved)
        pd.Timestamp("2024-01-15"),  # A row 1 (initial)
    ]


def test_interval_explicit_anchor_supports_same_cadence_reanchor():
    # Monthly customer moves billing date from the 15th to the 1st across two monthly intervals.
    rows = [
        {
            "id": "A",
            "origin": "2024-01-15",
            "start": "2024-01-15",
            "end": "2024-04-01",
            "event": 0,
            "cycle": "monthly",
            "bill_anchor": "2024-01-15",
        },
        {
            "id": "A",
            "origin": "2024-01-15",
            "start": "2024-04-01",
            "end": "2024-07-01",
            "event": 0,
            "cycle": "monthly",
            "bill_anchor": "2024-04-01",
        },
    ]
    design = StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        billing_cycle_col="cycle",
        cycle_anchor_col="bill_anchor",
    )
    assert design.cycle_anchor_col == "bill_anchor"
    assert design.canonical["bill_anchor"].tolist() == [
        pd.Timestamp("2024-01-15"),
        pd.Timestamp("2024-04-01"),
    ]


# --- 3. Propagation through temporal_holdout, landmark, and panel_folds ------------------------


def test_temporal_holdout_preserves_renewal_phase_without_post_cutoff_leakage():
    # Cutoff = 2024-06-01:
    # - Cust A switches monthly -> annual BEFORE cutoff (on 2024-03-15): train & test see annual +
    #   anchor 2024-03-15.
    # - Cust B switches monthly -> annual AFTER cutoff (on 2024-08-01): train & test.table see ONLY
    #   monthly + anchor 2024-01-10 (no post-cutoff cadence leakage into as-of-cutoff table).
    rows = [
        {
            "id": "A",
            "origin": "2024-01-01",
            "start": "2024-01-01",
            "end": "2024-03-15",
            "event": 0,
            "cycle": "monthly",
            "x": 1.0,
        },
        {
            "id": "A",
            "origin": "2024-01-01",
            "start": "2024-03-15",
            "end": "2025-04-01",
            "event": 0,
            "cycle": "annual",
            "x": 1.0,
        },
        {
            "id": "B",
            "origin": "2024-01-10",
            "start": "2024-01-10",
            "end": "2024-08-01",
            "event": 0,
            "cycle": "monthly",
            "x": 2.0,
        },
        {
            "id": "B",
            "origin": "2024-01-10",
            "start": "2024-08-01",
            "end": "2025-04-01",
            "event": 1,
            "cycle": "annual",
            "x": 2.0,
        },
    ]
    design = StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["x"],
        billing_cycle_col="cycle",
    )
    train, test = temporal_holdout(design, cutoff="2024-06-01")
    assert train.billing_cycle_col == "cycle"
    assert train.cycle_anchor_col == CYCLE_ANCHOR
    assert train.cycle_months == {"monthly": 1, "annual": 12}

    assert test.billing_cycle_col == "cycle"
    assert test.cycle_anchor_col == CYCLE_ANCHOR
    tt = test.table.set_index("id")
    assert tt.loc["A", "cycle"] == "annual"
    assert tt.loc["A", CYCLE_ANCHOR] == pd.Timestamp("2024-03-15")
    assert tt.loc["B", "cycle"] == "monthly"  # post-cutoff switch did NOT leak
    assert tt.loc["B", CYCLE_ANCHOR] == pd.Timestamp("2024-01-10")


def test_landmark_preserves_pre_landmark_cadence_and_anchor():
    # Cust A switches monthly -> annual at day 40 (2024-02-10); landmark at day 90 (2024-03-31).
    # Landmark design must keep anchor 2024-02-10 (NOT origin 2024-01-01 and NOT landmark date).
    rows = [
        {
            "id": "A",
            "origin": "2024-01-01",
            "start": "2024-01-01",
            "end": "2024-02-10",
            "event": 0,
            "cycle": "monthly",
            "x": 0.0,
        },
        {
            "id": "A",
            "origin": "2024-01-01",
            "start": "2024-02-10",
            "end": "2025-01-01",
            "event": 0,
            "cycle": "annual",
            "x": 1.0,
        },
        {
            "id": "B",
            "origin": "2024-01-01",
            "start": "2024-01-01",
            "end": "2024-08-01",
            "event": 1,
            "cycle": "quarterly",
            "x": 0.0,
        },
    ]
    design = StudyDesign.from_intervals(
        pd.DataFrame(rows),
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
        covariate_cols=["x"],
        billing_cycle_col="cycle",
    )
    lm = landmark(design, landmark_time=90.0)
    assert lm.billing_cycle_col == "cycle"
    assert lm.cycle_anchor_col == CYCLE_ANCHOR
    tbl = lm.derive().set_index("id")
    assert tbl.loc["A", "cycle"] == "annual"
    assert tbl.loc["A", CYCLE_ANCHOR] == pd.Timestamp("2024-02-10")
    assert tbl.loc["B", "cycle"] == "quarterly"
    assert tbl.loc["B", CYCLE_ANCHOR] == pd.Timestamp("2024-01-01")


def test_panel_folds_and_single_spell_holdout_preserve_billing_metadata():
    df = pd.DataFrame(
        {
            "id": [f"c{i}" for i in range(6)],
            "signup": [
                "2024-01-01",
                "2024-01-15",
                "2024-02-01",
                "2024-02-15",
                "2024-03-01",
                "2024-03-15",
            ],
            "churn": ["2024-04-01", None, "2024-09-01", None, None, "2024-10-01"],
            "cycle": ["monthly", "quarterly", "annual", "semiannual", "monthly", "annual"],
            "x": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        }
    )
    design = StudyDesign.from_event_dates(
        df,
        id_col="id",
        origin_col="signup",
        churn_date_col="churn",
        active_as_of="2024-12-31",
        covariate_cols=["x"],
        billing_cycle_col="cycle",
    )
    folds = panel_folds(design, k=3, seed=0)
    for tr, te in folds:
        assert tr.billing_cycle_col == "cycle"
        assert tr.cycle_anchor_col == CYCLE_ANCHOR
        assert tr.cycle_months == design.cycle_months
        assert te.billing_cycle_col == "cycle"
        assert te.cycle_anchor_col == CYCLE_ANCHOR

    train, test = temporal_holdout(design, cutoff="2024-06-01")
    assert train.billing_cycle_col == "cycle"
    assert train.cycle_anchor_col == CYCLE_ANCHOR
    assert test.billing_cycle_col == "cycle"
    assert test.cycle_anchor_col == CYCLE_ANCHOR
    assert CYCLE_ANCHOR in test.table.columns

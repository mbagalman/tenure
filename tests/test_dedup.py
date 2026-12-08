from __future__ import annotations

import pandas as pd
import pytest

from tenure import StudyDesign, TenureValidationError


def _dup_df():
    return pd.DataFrame(
        {
            "cid": ["a", "a", "b"],
            "start": ["2025-01-01", "2025-01-01", "2025-02-01"],
            "churn": ["2025-02-01", "2025-03-01", None],
        }
    )


def _build(df, **kwargs):
    return StudyDesign.from_event_dates(
        df,
        id_col="cid",
        origin_col="start",
        churn_date_col="churn",
        active_as_of="2025-06-01",
        **kwargs,
    )


def test_error_is_the_default():
    with pytest.raises(TenureValidationError):
        _build(_dup_df())


def test_keep_first_is_silent():
    sd = _build(_dup_df(), dedup_policy="keep-first")
    assert sd.n == 2


def test_keep_most_recent_warns():
    with pytest.warns(UserWarning, match="keep-most-recent"):
        sd = _build(_dup_df(), dedup_policy="keep-most-recent")
    assert sd.n == 2


def _unsorted_spells():
    """Customer 'a' has two spells listed LATEST FIRST; 'b' has one."""
    return pd.DataFrame(
        {
            "cid": ["a", "b", "a"],
            "start": ["2025-03-01", "2025-02-01", "2025-01-01"],
            "churn": [None, None, "2025-02-01"],  # a's first spell churned, the comeback is active
        }
    )


def test_keep_first_keeps_the_earliest_spell_not_the_first_row():
    sd = _build(_unsorted_spells(), dedup_policy="keep-first")
    table = sd.derive().set_index("id")
    assert table.loc["a", "origin"] == pd.Timestamp("2025-01-01")
    assert table.loc["a", "event"] == 1
    assert list(table.index) == ["b", "a"]  # kept rows stay in input order


def test_keep_most_recent_keeps_the_latest_spell_not_the_last_row():
    with pytest.warns(UserWarning, match="keep-most-recent"):
        sd = _build(_unsorted_spells(), dedup_policy="keep-most-recent")
    table = sd.derive().set_index("id")
    assert table.loc["a", "origin"] == pd.Timestamp("2025-03-01")
    assert table.loc["a", "event"] == 0


def test_origin_ties_fall_back_to_row_order():
    first = _build(_dup_df(), dedup_policy="keep-first").derive().set_index("id")
    assert first.loc["a", "exit_tenure"] == 31.0  # same start: the first row (churn Feb 1)
    with pytest.warns(UserWarning):
        last = _build(_dup_df(), dedup_policy="keep-most-recent").derive().set_index("id")
    assert last.loc["a", "exit_tenure"] == 59.0  # the last row (churn Mar 1)


def test_unknown_policy_raises():
    with pytest.raises(TenureValidationError):
        _build(_dup_df(), dedup_policy="bogus")

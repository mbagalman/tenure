"""T-05: a check that needs a declaration the user did not make is NOT_EVALUATED, never silent.

The motivating case: the left-truncated demo, declared without ``analysis_start``, used to
audit as ``clean`` with TNR001 and TNR002 simply absent -- the exact design that overstates LTV
by $10 per customer looked fine. The audit cannot detect a window cut from one table (missing
churns leave no rows), so it must say the question is open.
"""

from __future__ import annotations

import pandas as pd
import pytest

import tenure
from tenure.audit import Status
from tenure.outputs._common import audit_verdict


def _design(**kwargs):
    df = tenure.load_svod_demo(with_left_truncation=True)
    return tenure.StudyDesign.from_event_dates(
        df,
        id_col="customer_id",
        origin_col="signup_date",
        churn_date_col="churn_date",
        active_as_of="2026-05-31",
        **kwargs,
    )


def _by_id(report):
    return {r.check_id: r for r in [*report.results, *report.not_evaluated]}


def test_window_cut_without_declarations_is_not_evaluated_not_clean_silence():
    report = tenure.audit(_design())
    # Non-blocking; TNR006 (data evidence) warns on this design -- see test_audit_tnr006 ...
    assert report.ok
    assert [r.check_id for r in report.warnings] == ["TNR006"]
    # ... and the two window questions are reported open, with what to declare.
    assert [r.check_id for r in report.not_evaluated] == ["TNR001", "TNR002"]
    assert all(r.status is Status.NOT_EVALUATED for r in report.not_evaluated)
    tnr001 = report.not_evaluated[0]
    assert "analysis_start" in tnr001.remediation
    assert "includes_pre_entry_churners" in tnr001.remediation
    # Not-evaluated results never leak into the pass / warn / block buckets.
    assert all(r.status is not Status.NOT_EVALUATED for r in report.results)
    assert "TNR001" not in {r.check_id for r in report.passes}


def test_markdown_and_verdict_surface_open_questions():
    report = tenure.audit(_design())
    md = report.to_markdown()
    assert "not evaluated: 2" in md
    assert "## [NOT EVALUATED] TNR001" in md
    assert "## [NOT EVALUATED] TNR002" in md
    assert audit_verdict(report) == "0 block(s), 1 warning(s); not evaluated: TNR001, TNR002"
    assert "not_evaluated=2" in repr(report)


def test_not_evaluated_does_not_block_or_prevent_fitting():
    design = _design()
    report = tenure.audit(design, strictness="block")  # no raise
    assert report.ok
    assert design.audited
    tenure.KaplanMeier().fit(design)


def test_attested_complete_history_passes_tnr001_without_a_window():
    found = _by_id(tenure.audit(_design(includes_pre_entry_churners=True)))
    assert found["TNR001"].status is Status.PASS


def test_declared_incomplete_history_without_delayed_entry_blocks():
    # Previously returned None: the user said churns are missing and nothing modeled it.
    with pytest.raises(tenure.AuditBlockedError) as err:
        tenure.audit(_design(includes_pre_entry_churners=False))
    assert [r.check_id for r in err.value.report.blocks] == ["TNR001"]
    warned = tenure.audit(_design(includes_pre_entry_churners=False), strictness="warn")
    assert _by_id(warned)["TNR001"].status is Status.WARN


def test_delayed_entry_passes_tnr001_without_a_window():
    found = _by_id(tenure.audit(_design(event_observed_from="2024-01-01")))
    assert found["TNR001"].status is Status.PASS


def test_attested_origin_passes_tnr002_without_a_window():
    found = _by_id(tenure.audit(_design(attest_origin_correct=True)))
    assert found["TNR002"].status is Status.PASS


def test_full_declaration_leaves_nothing_open():
    report = tenure.audit(_design(analysis_start="2024-01-01", event_observed_from="2024-01-01"))
    assert report.not_evaluated == []
    assert audit_verdict(report) == "clean (no findings)"


def test_summary_metadata_carries_open_questions():
    design = _design()
    report = tenure.audit(design)
    km = tenure.KaplanMeier().fit(design)
    summary = tenure.summarize(km, period_margin=10.0, ltv_horizon=365.0, audit_report=report)
    assert summary.metadata["audit_verdict"].endswith("not evaluated: TNR001, TNR002")


def test_interval_design_reports_tnr002_open_with_interval_guidance():
    df = pd.DataFrame(
        {
            "id": ["a", "a", "b"],
            "origin": ["2025-01-01", "2025-01-01", "2025-02-01"],
            "start": ["2025-01-01", "2025-03-01", "2025-02-01"],
            "end": ["2025-03-01", "2025-05-01", "2025-06-01"],
            "event": [0, 1, 0],
        }
    )
    design = tenure.StudyDesign.from_intervals(
        df,
        id_col="id",
        origin_col="origin",
        interval_start_col="start",
        interval_end_col="end",
        event_col="event",
    )
    found = _by_id(tenure.audit(design))
    assert found["TNR001"].status is Status.PASS  # entry is explicit on interval rows
    assert found["TNR002"].status is Status.NOT_EVALUATED
    assert "Interval designs" in found["TNR002"].remediation

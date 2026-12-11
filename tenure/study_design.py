"""StudyDesign: the explicit-semantics ingress layer (the first AD-1 seam).

Two input schemas:
- ``from_event_dates`` -- origin + churn-date columns (null churn date = active).
- ``from_status`` -- origin + exit + status columns, with a ``status_map`` declaring each
  status's intent ({event, censored, exclude}).

The interval/counting-process schema arrives in a later (v0.3) slice.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd

from tenure._billing import resolve_cycle_anchors, validate_billing_cycles
from tenure._frame import CYCLE_ANCHOR, ENTRY, EVENT, EXIT, ID, ORIGIN, STATUS, to_tenure
from tenure.exceptions import TenureValidationError

_VALID_INTENTS = ("event", "censored", "exclude")
_DEDUP_POLICIES = ("error", "keep-first", "keep-most-recent")


def _coerce_ts(value, name: str) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise TenureValidationError(f"{name} is not a valid date: {value!r}")
    return ts


def _check_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise TenureValidationError(f"Missing required column(s): {missing}")


def _resolve_duplicates(
    data: pd.DataFrame, id_col: str, dedup_policy: str, origin_col: str
) -> pd.DataFrame:
    """Apply the duplicate-id policy. Default 'error' raises (no silent data mutation).

    'keep-first' keeps each id's EARLIEST-origin row (its first spell) -- the unbiased dedup;
    'keep-most-recent' keeps the LATEST-origin row and warns (it discards won-back customers'
    earlier spells -- a selection bias). Both choose by origin date, not by input row order, so
    unsorted data cannot silently keep an arbitrary spell; row order only breaks origin ties.
    Kept rows stay in their input order.
    """
    if dedup_policy not in _DEDUP_POLICIES:
        raise TenureValidationError(
            f"Unknown dedup_policy {dedup_policy!r}; use one of {_DEDUP_POLICIES}."
        )
    if not data[id_col].duplicated().any():
        return data
    n_dup = int(data[id_col].duplicated().sum())
    if dedup_policy == "error":
        raise TenureValidationError(
            f"{n_dup} duplicate value(s) in id_col={id_col!r}. Each row must be one analysis "
            "unit. Pass a per-spell unique key (e.g. subscription_id) as id_col, or choose a "
            "dedup_policy: 'keep-first' (unbiased) or 'keep-most-recent' (warns -- win-back "
            "selection bias)."
        )
    if dedup_policy == "keep-most-recent":
        warnings.warn(
            f"dedup_policy='keep-most-recent' kept the last of {n_dup} duplicate id row(s); this "
            "discards earlier spells of won-back customers and biases survival upward. Prefer "
            "'keep-first' or a per-spell subscription_id.",
            stacklevel=3,
        )
    keep = "last" if dedup_policy == "keep-most-recent" else "first"
    origin = pd.to_datetime(data[origin_col], errors="raise")
    if origin.isna().any():
        # Must raise HERE: sorting puts null origins last, so dedup would silently drop them
        # before _assemble's null-date guard could see them.
        raise TenureValidationError(
            f"{int(origin.isna().sum())} row(s) have a null {origin_col!r}; every row needs an "
            "origin date before duplicates can be resolved by date."
        )
    by_origin = data.iloc[np.argsort(origin.to_numpy(), kind="stable")]
    return by_origin.drop_duplicates(subset=id_col, keep=keep).sort_index().reset_index(drop=True)


def _build_covariate_mappings(data: pd.DataFrame, covariate_cols) -> dict:
    """Classify each covariate numeric vs categorical and reject nulls (Cox needs complete data)."""
    mappings: dict = {}
    for col in covariate_cols:
        series = data[col]
        if series.isna().any():
            raise TenureValidationError(
                f"covariate_cols column {col!r} has null value(s); regression models require "
                "complete-case data. Impute or drop those rows before building the design."
            )
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            levels = sorted(pd.unique(series.astype(str)).tolist())
            mappings[col] = {"kind": "categorical", "levels": levels, "baseline": levels[0]}
        else:
            mappings[col] = {"kind": "numeric"}
    return mappings


def _parse_optional_dates(series: pd.Series, col: str) -> pd.Series:
    """Parse an optional date column where true nulls mean 'no event' (active).

    A genuinely missing value (NaN/None/NaT, or a blank/whitespace string) is preserved as NaT.
    But a value that is PRESENT yet unparseable is a data error -- silently coercing it to NaT
    would mislabel that customer as active and inflate retention/LTV -- so we raise instead.
    """
    parsed = pd.to_datetime(series, errors="coerce")
    blank = series.isna()
    if series.dtype == object:
        blank = blank | (series.astype(str).str.strip() == "")
    unparseable = parsed.isna() & ~blank
    if unparseable.any():
        examples = pd.unique(series[unparseable])[:5].tolist()
        raise TenureValidationError(
            f"{int(unparseable.sum())} value(s) in {col!r} are present but not parseable as dates "
            f"(e.g. {examples}). A present-but-invalid date is not an active customer; fix or null "
            "those values."
        )
    return parsed


def _validate_binary_event(series: pd.Series, col: str) -> pd.Series:
    """Validate raw event_col values as exact 0/1 or booleans BEFORE casting to int.

    Casting directly via ``.astype(int)`` would silently truncate floats such as ``0.9`` -> ``0``
    and ``1.9`` -> ``1``.
    """
    if series.isna().any():
        raise TenureValidationError(f"{col!r} contains null value(s); event_col must be 0/1.")
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        vals = series.to_numpy()
        if not np.isfinite(vals).all() or not np.isin(vals, (0, 1)).all():
            raise TenureValidationError("event_col must contain only 0/1 (or boolean) values.")
        return series.astype(int)
    out = []
    for val in series.tolist():
        if isinstance(val, bool | np.bool_):
            out.append(int(val))
        elif isinstance(val, int | np.integer | float | np.floating) and val in (0, 1):
            out.append(int(val))
        else:
            raise TenureValidationError("event_col must contain only 0/1 (or boolean) values.")
    return pd.Series(out, index=series.index, dtype=int)


def _validate_intervals(ids, origin, start, end, event) -> None:
    """Per-subject interval checks: contiguous & non-overlapping, terminal-only event, start<end."""
    work = pd.DataFrame(
        {
            "id": np.asarray(ids),
            "origin": pd.to_datetime(np.asarray(origin)),
            "start": pd.to_datetime(np.asarray(start)),
            "end": pd.to_datetime(np.asarray(end)),
            "event": np.asarray(event, dtype=int),
        }
    )
    if not set(np.unique(work["event"].to_numpy())).issubset({0, 1}):
        raise TenureValidationError("event_col must contain only 0/1 (or boolean) values.")
    if (work["start"] >= work["end"]).any():
        raise TenureValidationError("Every interval needs interval_start < interval_end.")
    if (work.groupby("id")["origin"].nunique() > 1).any():
        raise TenureValidationError(
            "origin varies within an id; each subject must have a single origin across intervals."
        )

    ordered = work.sort_values(["id", "start"]).reset_index(drop=True)
    same_next = ordered["id"].to_numpy()[1:] == ordered["id"].to_numpy()[:-1]
    contiguous = ordered["start"].to_numpy()[1:] == ordered["end"].to_numpy()[:-1]
    if (same_next & ~contiguous).any():
        raise TenureValidationError(
            "Intervals for a subject must be contiguous and non-overlapping "
            "(each interval_start must equal the previous interval_end)."
        )
    is_last = np.append(~same_next, True)  # last row of each id
    if (ordered["event"].to_numpy()[~is_last] == 1).any():
        raise TenureValidationError(
            "event=1 is only allowed on a subject's terminal (last) interval."
        )
    if (ordered.groupby("id")["event"].sum() > 1).any():
        raise TenureValidationError("A subject may have at most one event.")


class StudyDesign:
    """An explicit, validated churn study design and its derived canonical table.

    The audit and estimators read the derived canonical table plus named design attributes --
    origin, ``analysis_start``, ``event_observed_from``, ``entry_modeled``,
    ``includes_pre_entry_churners``, the attestations, and (status schema) ``status_map`` and
    the excluded/unmapped/informative-censoring tracking.
    """

    def __init__(
        self,
        *,
        canonical: pd.DataFrame,
        analysis_start: pd.Timestamp | None,
        event_observed_from: pd.Timestamp | None,
        entry_modeled: bool,
        includes_pre_entry_churners: bool | None,
        group_cols: list[str],
        time_unit: str,
        covariate_cols: list | None = None,
        covariate_mappings: dict | None = None,
        interval: bool = False,
        attest_origin_correct: bool | None = None,
        attest_invariant_covariates: list | None = None,
        status_map: dict | None = None,
        n_excluded: int = 0,
        n_unmapped: int = 0,
        unmapped_statuses: list | None = None,
        informative_censoring_statuses: list | None = None,
        active_as_of: pd.Timestamp | None = None,
        billing_cycle_col: str | None = None,
        cycle_anchor_col: str | None = None,
        cycle_months: dict[str, int] | None = None,
    ) -> None:
        self.canonical = canonical
        self.analysis_start = analysis_start
        self.event_observed_from = event_observed_from
        self.entry_modeled = entry_modeled
        self.includes_pre_entry_churners = includes_pre_entry_churners
        self.group_cols = list(group_cols)
        self.time_unit = time_unit
        self.covariate_cols = list(covariate_cols or [])
        self.covariate_mappings = dict(covariate_mappings or {})
        self.interval = interval
        self.attest_origin_correct = attest_origin_correct
        self.attest_invariant_covariates = list(attest_invariant_covariates or [])
        self.status_map = status_map
        self.n_excluded = n_excluded
        self.n_unmapped = n_unmapped
        self.unmapped_statuses = list(unmapped_statuses or [])
        self.informative_censoring_statuses = list(informative_censoring_statuses or [])
        # Snapshot date (single-spell schemas). Subjects censored AT it are current customers;
        # censored earlier means a non-churn exit (e.g. a migration), not a live customer.
        self.active_as_of = active_as_of
        # Optional billing-cycle metadata (T-18, docs/discrete-billing-plan.md).
        self.billing_cycle_col = billing_cycle_col
        self.cycle_anchor_col = cycle_anchor_col
        self.cycle_months: dict[str, int] = dict(cycle_months or {})
        # Set True once audit() has run on this design; gates fitting when rows were silently
        # dropped (n_unmapped > 0) so the low-level path cannot bypass the design audit.
        self.audited = False
        # Check IDs of the last strict audit's blocking findings; non-empty -> unfittable until a
        # clean or strictness="warn" audit returns (ensure_estimable enforces it).
        self.audit_blocked: list[str] = []

    @property
    def origin(self) -> pd.Series:
        """Per-subject origin (customer birth / t=0) as a datetime Series."""
        return self.canonical[ORIGIN]

    @property
    def n(self) -> int:
        return len(self.canonical)

    def derive(self) -> pd.DataFrame:
        """Return a copy of the inspectable canonical survival table."""
        return self.canonical.copy()

    def encode_covariates(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Encode covariates to a numeric design matrix (numeric as-is; categorical one-hot,
        drop-first) using the stored ``covariate_mappings`` -- so callers query with raw labels.
        """
        columns: dict = {}
        for col, mapping in self.covariate_mappings.items():
            if mapping["kind"] == "numeric":
                columns[col] = pd.to_numeric(frame[col]).astype(float).to_numpy()
            else:
                known = set(mapping["levels"])
                unknown = sorted(set(frame[col].astype(str).unique()) - known)
                if unknown:
                    raise TenureValidationError(
                        f"Covariate {col!r} has level(s) {unknown} not seen at fit time "
                        f"(known: {sorted(known)}). An unknown level would be silently encoded as "
                        "the baseline; fix the value or refit with it present."
                    )
                for level in mapping["levels"][1:]:  # drop the baseline level
                    name = f"{col}_{level}"
                    columns[name] = (frame[col].astype(str) == level).astype(float).to_numpy()
        if not columns:
            return pd.DataFrame(index=frame.index)
        return pd.DataFrame(columns, index=frame.index)

    def __repr__(self) -> str:
        return (
            f"StudyDesign(n={self.n}, time_unit={self.time_unit!r}, "
            f"entry_modeled={self.entry_modeled}, n_excluded={self.n_excluded})"
        )

    @classmethod
    def _assemble(
        cls,
        data: pd.DataFrame,
        *,
        ids,
        origin,
        exit_date,
        event,
        status_label,
        group_cols: list[str],
        covariate_cols=(),
        interval: bool = False,
        analysis_start_ts,
        event_observed_from_ts,
        entry_col: str | None,
        includes_pre_entry_churners,
        time_unit: str,
        attest_origin_correct=None,
        attest_invariant_covariates=None,
        status_map=None,
        n_excluded: int = 0,
        n_unmapped: int = 0,
        unmapped_statuses=None,
        informative_censoring_statuses=None,
        active_as_of_ts=None,
        billing_cycle_col: str | None = None,
        cycle_anchor_col: str | None = None,
        cycle_lengths: Mapping[str, int] | None = None,
        interval_start=None,
    ) -> StudyDesign:
        """Shared finalizer: validate, derive tenures, and build the canonical table."""
        if billing_cycle_col is None:
            if cycle_anchor_col is not None:
                raise TenureValidationError("cycle_anchor_col requires billing_cycle_col.")
            if cycle_lengths is not None:
                raise TenureValidationError("cycle_lengths requires billing_cycle_col.")

        origin = pd.to_datetime(origin).reset_index(drop=True)
        exit_date = pd.to_datetime(exit_date).reset_index(drop=True)

        if len(origin) == 0:
            raise TenureValidationError(
                "Study design has zero rows (after dedup / exclusions / unmapped drops); "
                "nothing to analyze."
            )
        if origin.isna().any() or exit_date.isna().any():
            raise TenureValidationError(
                "origin/exit contain null dates; every analysis row needs a valid origin and "
                "exit (active customers exit at the snapshot date)."
            )

        if (origin > exit_date).any():
            bad = int((origin > exit_date).sum())
            raise TenureValidationError(
                f"{bad} row(s) have origin after their exit date; check origin/exit/active_as_of."
            )

        exit_tenure = pd.Series(to_tenure(exit_date, origin, time_unit)).clip(lower=0.0)

        if entry_col is not None:
            entry_date = pd.to_datetime(data[entry_col], errors="raise").reset_index(drop=True)
            if entry_date.isna().any():
                bad = int(entry_date.isna().sum())
                raise TenureValidationError(
                    f"{bad} row(s) have a missing {entry_col!r} date. An explicit entry column "
                    "declares when each subject's observation began; a blank one would leave the "
                    "delayed-entry risk set undefined. Fill it (use the origin date for subjects "
                    "observed from signup) or drop those rows."
                )
            entry_tenure = pd.Series(to_tenure(entry_date, origin, time_unit)).clip(lower=0.0)
        elif event_observed_from_ts is not None:
            entry_tenure = pd.Series(to_tenure(event_observed_from_ts, origin, time_unit)).clip(
                lower=0.0
            )
        else:
            entry_tenure = pd.Series(0.0, index=range(len(origin)))

        entry_modeled = (entry_col is not None) or (event_observed_from_ts is not None)

        if entry_modeled and (entry_tenure >= exit_tenure).any():
            same_day_zero = (entry_tenure == 0.0) & (exit_tenure == 0.0)
            pre_entry = (entry_tenure >= exit_tenure) & ~same_day_zero
            n_pre = int(pre_entry.sum())
            n_zero = int(same_day_zero.sum())
            if n_pre > 0 and n_zero == 0:
                raise TenureValidationError(
                    f"{n_pre} row(s) have entry tenure >= exit tenure -- these subjects exited "
                    "before or on observation start (event_observed_from / entry_col) and are "
                    "unobservable under this design. Exclude pre-entry churners before analysis "
                    "(or set event_observed_from to the day before the first observed churn if "
                    "churns occurred on that date)."
                )
            if n_zero > 0 and n_pre == 0:
                raise TenureValidationError(
                    f"{n_zero} row(s) have zero observed follow-up (entry tenure == exit tenure "
                    "== 0, e.g. customers who signed up on active_as_of or churned on their "
                    "signup day). Delayed-entry risk sets require exit_tenure > entry_tenure; "
                    "advance active_as_of past the snapshot day (e.g. next calendar midnight) "
                    "or exclude zero-follow-up rows."
                )
            raise TenureValidationError(
                f"{n_pre + n_zero} row(s) have entry tenure >= exit tenure "
                f"({n_pre} pre-entry exit(s) on or before observation start, plus {n_zero} "
                "zero-follow-up row(s) with entry == exit == 0, e.g. signups on active_as_of). "
                "Exclude pre-entry churners and zero-follow-up rows (or advance active_as_of "
                "past signup dates) before analysis."
            )

        canonical = pd.DataFrame(
            {
                ID: np.asarray(ids),
                ORIGIN: origin.to_numpy(),
                ENTRY: entry_tenure.to_numpy(dtype=float),
                EXIT: exit_tenure.to_numpy(dtype=float),
                EVENT: np.asarray(event, dtype=int),
                STATUS: np.asarray(status_label),
            }
        )
        for col in dict.fromkeys([*group_cols, *covariate_cols]):
            canonical[col] = data[col].to_numpy()

        cycle_months: dict[str, int] = {}
        resolved_anchor_col: str | None = None
        if billing_cycle_col is not None:
            cycle_months = validate_billing_cycles(
                data[billing_cycle_col], billing_cycle_col, cycle_lengths
            )
            anchors = resolve_cycle_anchors(
                data,
                ids=ids,
                origin=origin,
                billing_cycle_col=billing_cycle_col,
                cycle_anchor_col=cycle_anchor_col,
                interval=interval,
                interval_start=interval_start,
            )
            if billing_cycle_col not in canonical.columns:
                canonical[billing_cycle_col] = data[billing_cycle_col].to_numpy()
            resolved_anchor_col = cycle_anchor_col if cycle_anchor_col is not None else CYCLE_ANCHOR
            if cycle_anchor_col is None and resolved_anchor_col in canonical.columns:
                raise TenureValidationError(
                    f"Column {resolved_anchor_col!r} collides with the derived renewal-anchor "
                    "column; pass cycle_anchor_col explicitly or rename that column."
                )
            canonical[resolved_anchor_col] = anchors.to_numpy()

        covariate_mappings = _build_covariate_mappings(data, covariate_cols)

        return cls(
            canonical=canonical,
            analysis_start=analysis_start_ts,
            event_observed_from=event_observed_from_ts,
            entry_modeled=entry_modeled,
            includes_pre_entry_churners=includes_pre_entry_churners,
            group_cols=group_cols,
            time_unit=time_unit,
            covariate_cols=list(covariate_cols),
            covariate_mappings=covariate_mappings,
            interval=interval,
            attest_origin_correct=attest_origin_correct,
            attest_invariant_covariates=attest_invariant_covariates,
            status_map=status_map,
            n_excluded=n_excluded,
            n_unmapped=n_unmapped,
            unmapped_statuses=unmapped_statuses,
            informative_censoring_statuses=informative_censoring_statuses,
            active_as_of=active_as_of_ts,
            billing_cycle_col=billing_cycle_col,
            cycle_anchor_col=resolved_anchor_col,
            cycle_months=cycle_months,
        )

    @classmethod
    def from_event_dates(
        cls,
        df: pd.DataFrame,
        *,
        id_col: str,
        origin_col: str,
        churn_date_col: str,
        active_as_of: str | pd.Timestamp,
        analysis_start: str | pd.Timestamp | None = None,
        entry_col: str | None = None,
        event_observed_from: str | pd.Timestamp | None = None,
        includes_pre_entry_churners: bool | None = None,
        group_cols: list[str] | None = None,
        covariate_cols: list[str] | None = None,
        time_unit: str = "day",
        dedup_policy: str = "error",
        attest_origin_correct: bool | None = None,
        attest_invariant_covariates: list[str] | None = None,
        billing_cycle_col: str | None = None,
        cycle_anchor_col: str | None = None,
        cycle_lengths: Mapping[str, int] | None = None,
    ) -> StudyDesign:
        """Build a design from origin + churn-date columns (null churn date = active).

        The event-date schema: one row per subject, churn expressed as a date. A subject with a
        churn date on or before ``active_as_of`` is an event; a null churn date (or one after the
        snapshot) is right-censored at ``active_as_of``. This is the constructor to reach for when
        your data records *when* customers left rather than a status label (see ``from_status``
        for the label form, ``from_intervals`` for time-varying covariates).

        Args:
            df: One row per subject. You own any cleaning/dedup upstream of this call.
            id_col: Column of unique subject (or subscription) ids. Duplicates are governed by
                ``dedup_policy`` and, left unresolved, block the audit (FR-SD-7).
            origin_col: Signup/start date column. This is tenure ``t = 0``, kept distinct from
                calendar time throughout.
            churn_date_col: Churn/cancel date column. A present-but-unparseable value raises; only
                true nulls/blank strings are treated as still-active (no silent coercion to active).
            active_as_of: Snapshot date. Subjects still active are right-censored here.
            analysis_start: Optional start of the observation window (calendar date). Used by the
                audit to reason about observation completeness.
            entry_col: Optional explicit delayed-entry date column, when subjects enter the risk
                set at a known date after their origin.
            event_observed_from: Date event recording began (a Window-Cut study, e.g. a billing
                migration). Older subjects enter with delayed entry at tenure
                ``event_observed_from - origin``. Supplying this clears the TNR001 left-truncation
                block; omitting it on a window-cut design is exactly what TNR001 catches.
            includes_pre_entry_churners: Coarse fallback attestation for TNR001 when you cannot
                supply ``event_observed_from`` but can vouch that pre-window churners are present
                (so the cohort is not survivor-biased).
            group_cols: Columns to stratify curves by (the estimator ``by=`` keys).
            covariate_cols: Columns exposed to covariate models (e.g. ``CoxPH``).
            time_unit: Unit for tenure/horizons. Default ``"day"``.
            dedup_policy: ``"error"`` (default, raises on duplicate ids), ``"keep-first"``
                (unbiased), or ``"keep-most-recent"`` (warns -- win-back selection bias).
            attest_origin_correct: Set ``True`` to attest a genuine origin and clear TNR002 when
                the check cannot otherwise verify it.
            attest_invariant_covariates: Names of covariates you attest are origin-time-legitimate
                (e.g. an annual plan that can only exist after month one), clearing TNR004 for them.
            billing_cycle_col: Optional column naming each subject's billing cadence (``"monthly"``,
                ``"quarterly"``, ``"semiannual"``, ``"annual"``, or custom labels via
                ``cycle_lengths``).
            cycle_anchor_col: Optional explicit renewal-anchor date column (e.g. cycle start or
                next renewal date) when ``origin_col`` cannot recover the renewal phase (delayed
                entrants or same-cadence re-anchors). Requires ``billing_cycle_col``.
            cycle_lengths: Optional mapping of custom cadence label -> positive integer calendar
                months, extending the built-in vocabulary. Requires ``billing_cycle_col``.

        Returns:
            A :class:`StudyDesign` over the canonical internal table, ready for ``audit`` and then
            an estimator.
        """
        group_cols = list(group_cols or [])
        covariate_cols = list(covariate_cols or [])
        required = [id_col, origin_col, churn_date_col, *group_cols, *covariate_cols]
        if entry_col is not None:
            required.append(entry_col)
        if billing_cycle_col is not None:
            required.append(billing_cycle_col)
        if cycle_anchor_col is not None:
            required.append(cycle_anchor_col)
        _check_columns(df, required)

        data = _resolve_duplicates(df.reset_index(drop=True), id_col, dedup_policy, origin_col)

        active_as_of_ts = _coerce_ts(active_as_of, "active_as_of")
        if active_as_of_ts is None:
            raise TenureValidationError("active_as_of is required for the event-date schema.")
        analysis_start_ts = _coerce_ts(analysis_start, "analysis_start")
        event_observed_from_ts = _coerce_ts(event_observed_from, "event_observed_from")

        origin = pd.to_datetime(data[origin_col], errors="raise")
        churn = _parse_optional_dates(data[churn_date_col], churn_date_col)
        event = churn.notna() & (churn <= active_as_of_ts)
        exit_date = churn.where(event, active_as_of_ts)
        status_label = np.where(event, "churn", "active")

        return cls._assemble(
            data,
            ids=data[id_col],
            origin=origin,
            exit_date=exit_date,
            event=event.astype(int),
            status_label=status_label,
            group_cols=group_cols,
            covariate_cols=covariate_cols,
            analysis_start_ts=analysis_start_ts,
            event_observed_from_ts=event_observed_from_ts,
            entry_col=entry_col,
            includes_pre_entry_churners=includes_pre_entry_churners,
            time_unit=time_unit,
            attest_origin_correct=attest_origin_correct,
            attest_invariant_covariates=attest_invariant_covariates,
            active_as_of_ts=active_as_of_ts,
            billing_cycle_col=billing_cycle_col,
            cycle_anchor_col=cycle_anchor_col,
            cycle_lengths=cycle_lengths,
        )

    @classmethod
    def from_status(
        cls,
        df: pd.DataFrame,
        *,
        id_col: str,
        origin_col: str,
        exit_col: str,
        status_col: str,
        status_map: dict,
        active_as_of: str | pd.Timestamp,
        analysis_start: str | pd.Timestamp | None = None,
        entry_col: str | None = None,
        event_observed_from: str | pd.Timestamp | None = None,
        includes_pre_entry_churners: bool | None = None,
        group_cols: list[str] | None = None,
        covariate_cols: list[str] | None = None,
        time_unit: str = "day",
        dedup_policy: str = "error",
        attest_origin_correct: bool | None = None,
        attest_invariant_covariates: list[str] | None = None,
        billing_cycle_col: str | None = None,
        cycle_anchor_col: str | None = None,
        cycle_lengths: Mapping[str, int] | None = None,
    ) -> StudyDesign:
        """Build a design from origin + exit + status columns via an explicit ``status_map``.

        Each status maps to one of {event, censored, exclude}, interpreted as an **exit
        disposition observed on or before ``active_as_of``**:

        - An exit after ``active_as_of`` is censored at the snapshot (the subject was active
          then), as in ``from_event_dates``: a post-snapshot outcome -- including a future exit
          status mapped to ``exclude`` -- never enters the fit or drops a historically at-risk
          subject. (If you need to drop baseline-ineligible rows such as internal test accounts
          regardless of date, filter them out before calling ``from_status``.)
        - Excluded rows (exiting on or before ``active_as_of``) are dropped and counted
          (``n_excluded``); statuses absent from the map are also dropped and counted
          (``n_unmapped``) and flagged by the audit (TNR003) -- never silently coerced.
        """
        group_cols = list(group_cols or [])
        covariate_cols = list(covariate_cols or [])
        required = [id_col, origin_col, exit_col, status_col, *group_cols, *covariate_cols]
        if entry_col is not None:
            required.append(entry_col)
        if billing_cycle_col is not None:
            required.append(billing_cycle_col)
        if cycle_anchor_col is not None:
            required.append(cycle_anchor_col)
        _check_columns(df, required)

        bad_intents = set(status_map.values()) - set(_VALID_INTENTS)
        if bad_intents:
            raise TenureValidationError(
                f"status_map values must be in {_VALID_INTENTS}; got {sorted(bad_intents)}."
            )

        data = _resolve_duplicates(df.reset_index(drop=True), id_col, dedup_policy, origin_col)

        active_as_of_ts = _coerce_ts(active_as_of, "active_as_of")
        if active_as_of_ts is None:
            raise TenureValidationError("active_as_of is required for the status schema.")
        analysis_start_ts = _coerce_ts(analysis_start, "analysis_start")
        event_observed_from_ts = _coerce_ts(event_observed_from, "event_observed_from")

        # As-of censoring BEFORE applying exit dispositions: a subject whose exit falls after
        # active_as_of was active at the snapshot, so a post-snapshot outcome (churn, upgrade
        # mapped to exclude, etc.) must neither enter the fit nor drop them from the historical
        # risk set.
        raw_exit = pd.to_datetime(data[exit_col], errors="raise")
        after_snapshot = (raw_exit > active_as_of_ts).to_numpy()

        status = data[status_col]
        observed = ~after_snapshot
        intent = status.map(status_map)
        present_obs = list(pd.unique(status[observed]))
        unmapped_statuses = [s for s in present_obs if s not in status_map]
        n_unmapped = int((observed & intent.isna().to_numpy()).sum())
        n_excluded = int((observed & (intent == "exclude").to_numpy()).sum())

        keep = after_snapshot | intent.isin(("event", "censored")).to_numpy()
        kept = data.loc[keep].reset_index(drop=True)
        kept_after = after_snapshot[keep]
        kept_intent = intent[keep].reset_index(drop=True)
        origin = pd.to_datetime(kept[origin_col], errors="raise")
        exit_date = raw_exit.loc[keep].reset_index(drop=True)
        event = (kept_intent == "event").astype(int)
        status_label = kept[status_col].reset_index(drop=True)

        if kept_after.any():
            exit_date = exit_date.where(~kept_after, active_as_of_ts)
            event = event.where(~kept_after, 0)
            status_label = pd.Series(
                np.where(kept_after, "active", status_label.astype(object).to_numpy())
            )

        # Informative censoring: censored rows that exit before the snapshot are not ordinary
        # administrative right-censoring (TNR003 warns).
        censored_early = (event == 0) & (exit_date < active_as_of_ts)
        informative = sorted({s for s in status_label[censored_early.to_numpy()]})

        return cls._assemble(
            kept,
            ids=kept[id_col],
            origin=origin,
            exit_date=exit_date,
            event=event,
            status_label=status_label,
            group_cols=group_cols,
            covariate_cols=covariate_cols,
            analysis_start_ts=analysis_start_ts,
            event_observed_from_ts=event_observed_from_ts,
            entry_col=entry_col,
            includes_pre_entry_churners=includes_pre_entry_churners,
            time_unit=time_unit,
            attest_origin_correct=attest_origin_correct,
            attest_invariant_covariates=attest_invariant_covariates,
            status_map=dict(status_map),
            n_excluded=n_excluded,
            n_unmapped=n_unmapped,
            unmapped_statuses=unmapped_statuses,
            informative_censoring_statuses=informative,
            active_as_of_ts=active_as_of_ts,
            billing_cycle_col=billing_cycle_col,
            cycle_anchor_col=cycle_anchor_col,
            cycle_lengths=cycle_lengths,
        )

    @classmethod
    def from_intervals(
        cls,
        df: pd.DataFrame,
        *,
        id_col: str,
        origin_col: str,
        interval_start_col: str,
        interval_end_col: str,
        event_col: str,
        covariate_cols: list[str] | None = None,
        group_cols: list[str] | None = None,
        time_unit: str = "day",
        billing_cycle_col: str | None = None,
        cycle_anchor_col: str | None = None,
        cycle_lengths: Mapping[str, int] | None = None,
    ) -> StudyDesign:
        """Build a counting-process (start-stop) design with time-varying covariates.

        One row per (subject, interval); a subject's covariates may change between intervals.
        ``event_col`` is 1 only on the subject's terminal interval (if they churned). This reuses
        the canonical columns -- ``entry_tenure`` is the interval start, ``exit_tenure`` the
        interval stop -- so KM and the business outputs consume it unchanged (DV3-1 / A1).
        Repeated ``id_col`` values are expected here (id-uniqueness is not enforced).
        """
        covariate_cols = list(covariate_cols or [])
        group_cols = list(group_cols or [])
        required = [
            id_col,
            origin_col,
            interval_start_col,
            interval_end_col,
            event_col,
            *covariate_cols,
            *group_cols,
        ]
        if billing_cycle_col is not None:
            required.append(billing_cycle_col)
        if cycle_anchor_col is not None:
            required.append(cycle_anchor_col)
        _check_columns(df, required)

        data = df.reset_index(drop=True)
        origin = pd.to_datetime(data[origin_col], errors="raise")
        start = pd.to_datetime(data[interval_start_col], errors="raise")
        end = pd.to_datetime(data[interval_end_col], errors="raise")
        event = _validate_binary_event(data[event_col], event_col)

        _validate_intervals(data[id_col], origin, start, end, event)

        status_label = np.where(event.to_numpy() == 1, "churn", "active")

        return cls._assemble(
            data,
            ids=data[id_col],
            origin=origin,
            exit_date=end,
            event=event,
            status_label=status_label,
            group_cols=group_cols,
            covariate_cols=covariate_cols,
            interval=True,
            analysis_start_ts=None,
            event_observed_from_ts=None,
            entry_col=interval_start_col,  # entry_tenure = interval_start - origin
            includes_pre_entry_churners=None,
            time_unit=time_unit,
            billing_cycle_col=billing_cycle_col,
            cycle_anchor_col=cycle_anchor_col,
            cycle_lengths=cycle_lengths,
            interval_start=start,
        )

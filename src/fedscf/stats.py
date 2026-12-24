"""Point estimates and standard errors for the SCF, by the Fed's method.

The method is the one in the SCF codebook (``codebk2025.txt``, section
"SAMPLING ERROR" and its ``MEANIT`` macro, and ``MACRO MISECOMP``) and in the
Fed's `standard error note
<https://www.federalreserve.gov/econres/files/Standard_Error_Documentation.pdf>`_:

* point estimate: the mean of the per-implicate estimates;
* imputation variance: the variance of those estimates, with divisor
  ``m - 1``;
* sampling variance: the variance of the statistic across the 999 replicate
  weights, computed on the first implicate, with divisor ``R - 1`` around the
  mean of the replicate estimates;
* standard error: ``sqrt(sampling variance + (1 + 1/m) * imputation variance)``,
  which is the codebook's ``SQRT((6/5)*imputation variance + sampling
  variance)`` for the SCF's five implicates.

Each implicate's statistic is computed with weights that sum to that
implicate's population, and each replicate's with that replicate's weights, so
a mean or a quantile is normalised by the weight total of the rows it is
computed on. That is what ``MEANIT`` does when called with ``WHERE=``. Called
without it, ``MEANIT`` divides every implicate's and every replicate's sums by
one population, the main weight's total over the five implicates divided by
five. :func:`meanit` implements both branches for the mean and the median; on
the 2025 extract they put the standard error of median net worth $1.50 apart
(about 0.02 percent).

:func:`pool` is the combining step on its own, for estimates and variances
computed any other way (a regression run once per implicate, say).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fedscf.read import (
    FAMILY_ID,
    N_IMPLICATES,
    N_REPLICATES,
    RECORD_ID,
    data_waves,
    implicates_present,
    recorded_files,
    recorded_implicates,
    recorded_waves,
)

__all__ = [
    "Estimate",
    "MeanitResult",
    "Statistic",
    "estimate",
    "mean",
    "meanit",
    "median",
    "pool",
    "quantile",
    "ratio",
    "replicate_variance",
    "total",
    "weighted_mean",
    "weighted_quantile",
    "weighted_total",
]

#: A statistic maps a frame's rows and one weight per row to a number.
Statistic = Callable[[pd.DataFrame, np.ndarray], float]

ArrayLike = Sequence[float] | np.ndarray | pd.Series


def _floats(values: ArrayLike) -> np.ndarray:
    """``values`` as float64, with pandas' missing values (``pd.NA``) as NaN."""
    if isinstance(values, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        return values.to_numpy(dtype="float64", na_value=np.nan)
    return np.asarray(values, dtype="float64")


def _check_weights(weights: np.ndarray, what: str = "weights") -> np.ndarray:
    if not (np.isfinite(weights).all() and (weights >= 0).all()):
        raise ValueError(f"{what} must be finite, non-negative numbers")
    return weights


def _arrays(values: ArrayLike, weights: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    x = _floats(values)
    w = _floats(weights)
    if x.ndim != 1 or x.shape != w.shape:
        raise ValueError("values and weights must be one-dimensional and aligned")
    return x, _check_weights(w)


def weighted_total(values: ArrayLike, weights: ArrayLike) -> float:
    """``sum(values * weights)``."""
    x, w = _arrays(values, weights)
    return float(np.dot(x, w))


def weighted_mean(values: ArrayLike, weights: ArrayLike) -> float:
    """``sum(values * weights) / sum(weights)``; NaN when the weights sum to zero."""
    x, w = _arrays(values, weights)
    denominator = w.sum()
    return float(np.dot(x, w) / denominator) if denominator > 0 else math.nan


def weighted_quantile(values: ArrayLike, weights: ArrayLike, q: float) -> float:
    """The smallest value whose cumulative weight share reaches ``q``.

    This is the median rule in the codebook's ``MEANIT`` macro
    (``IMP[MIN(LOC(IMP[,2]>=.5)),1]``), extended to any ``q`` in ``(0, 1]``,
    and compares as exactly as the macro does: shares are floating-point
    numbers, so a share that is ``q`` in exact arithmetic may come out a
    rounding error below it, and then the next value is returned. Rows of
    equal value are summed in order of weight, so the result depends on the
    rows and not on their order. ``q = 1`` returns the largest value. The
    result is always one of ``values``. Rows with zero weight are ignored;
    the result is NaN when no row has positive weight or a value is missing.
    Weights whose total is too large for a float raise.
    """
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    x, w = _arrays(values, weights)
    positive = w > 0
    x, w = x[positive], w[positive]
    if x.size == 0:
        return math.nan
    if np.isnan(x).any():
        return math.nan
    reached = _first_reaching(x, w, q)  # raises when the total overflows
    if q == 1:
        # Every share reaches one only at the end, but a sum can absorb a
        # small last weight and reach one early.
        return float(x.max())
    # The last share is the total over itself, exactly one, so q is reached.
    return math.nan if reached is None else reached


def _first_reaching(
    x: np.ndarray, w: np.ndarray, q: float, population: float | None = None
) -> float | None:
    """``x[MIN(LOC(share >= q))]`` with rows sorted by value; ``None`` if none.

    The share is the cumulative weight over ``population``, by default the
    rows' own total (the last cumulative sum). Rows of equal value are summed
    in order of weight. Every quantile in this module goes through here, so
    :func:`estimate` and :func:`meanit` locate a median identically.
    """
    order = np.lexsort((w, x))
    with np.errstate(over="ignore"):  # an infinite total raises below
        cumulative = np.cumsum(w[order])
    if cumulative.size == 0:
        return None
    if population is None:
        population = float(cumulative[-1])
    if not math.isfinite(cumulative[-1]):
        raise ValueError(_TOO_LARGE)
    reached = np.flatnonzero(cumulative / population >= q)
    return float(x[order][reached[0]]) if reached.size else None


def total(column: str) -> Statistic:
    """Statistic: the weighted total of ``column``."""
    return lambda frame, weights: weighted_total(frame[column], weights)


def mean(column: str) -> Statistic:
    """Statistic: the weighted mean of ``column``."""
    return lambda frame, weights: weighted_mean(frame[column], weights)


def quantile(column: str, q: float) -> Statistic:
    """Statistic: the weighted ``q`` quantile of ``column``."""
    return lambda frame, weights: weighted_quantile(frame[column], weights, q)


def median(column: str) -> Statistic:
    """Statistic: the weighted median of ``column``."""
    return quantile(column, 0.5)


def ratio(numerator: str, denominator: str) -> Statistic:
    """Statistic: one column's weighted total over another's.

    The totals run over every row, so for the mean of a variable within a
    group, flagged by a 0/1 ``denominator``, the ``numerator`` must already be
    zero outside the group: ``ratio("owner_income", "owner")`` with
    ``owner_income = income * owner``. With a 0/1 ``numerator`` that lies
    within the group it is a share.
    """

    def statistic(frame: pd.DataFrame, weights: np.ndarray) -> float:
        bottom = weighted_total(frame[denominator], weights)
        if bottom == 0:
            return math.nan
        return weighted_total(frame[numerator], weights) / bottom

    return statistic


@dataclass(frozen=True)
class Estimate:
    """A multiply-imputed estimate and the two parts of its variance."""

    #: Mean of the per-implicate estimates.
    estimate: float
    #: Variance from sampling: the replicate-weight variance, or for
    #: :func:`pool` the mean of the per-implicate variances.
    sampling_variance: float
    #: Variance across implicates, with divisor ``m - 1``.
    imputation_variance: float
    #: The per-implicate estimates.
    implicate_estimates: tuple[float, ...]

    @property
    def n_implicates(self) -> int:
        return len(self.implicate_estimates)

    @property
    def variance(self) -> float:
        """``sampling_variance + (1 + 1/m) * imputation_variance``."""
        inflation = 1.0 + 1.0 / self.n_implicates
        return self.sampling_variance + inflation * self.imputation_variance

    @property
    def standard_error(self) -> float:
        return math.sqrt(self.variance)


def _between(estimates: np.ndarray) -> float:
    # Identical estimates carry no imputation variance. Returning exactly zero,
    # not the rounding error of a mean, makes the pooled variance equal the
    # sampling variance bit for bit.
    if (estimates == estimates[0]).all():
        return 0.0
    return float(np.var(estimates, ddof=1))


def pool(
    estimates: Sequence[float] | np.ndarray,
    variances: Sequence[float] | np.ndarray | float,
) -> Estimate:
    """Combine per-implicate estimates and variances (Rubin's rules).

    Args:
        estimates: One estimate per implicate; at least two.
        variances: The sampling variance of each estimate, or a single number
            that applies to all of them. The codebook's ``MISECOMP`` passes one
            per implicate (squared standard errors); ``MEANIT`` passes the one
            replicate-weight variance computed on the first implicate.

    Returns:
        The pooled estimate, with ``variance = mean(variances) +
        (1 + 1/m) * var(estimates, ddof=1)``.
    """
    values = np.asarray(estimates, dtype="float64")
    if values.ndim != 1 or values.size < 2:
        raise ValueError(
            "pooling needs one estimate from each of two or more implicates"
        )
    within = np.asarray(variances, dtype="float64")
    if within.ndim == 0:
        within = np.full(values.shape, float(within))
    if within.shape != values.shape:
        raise ValueError("give one variance per estimate, or a single variance")
    if not np.isfinite(values).all():
        raise ValueError("estimates must be finite")
    if np.isnan(within).any() or (within < 0).any():
        raise ValueError("variances must be non-negative numbers")
    # A single shared variance is its own mean; do not round-trip it.
    shared = (within == within[0]).all()
    return _combine(values, float(within[0] if shared else within.mean()))


def _combine(values: np.ndarray, sampling_variance: float) -> Estimate:
    # As in _between: identical estimates pool to that value, not to the
    # rounding error of their mean.
    identical = bool((values == values[0]).all())
    return Estimate(
        estimate=float(values[0] if identical else values.mean()),
        sampling_variance=sampling_variance,
        imputation_variance=_between(values),
        implicate_estimates=tuple(float(value) for value in values),
    )


def replicate_variance(replicate_estimates: Sequence[float] | np.ndarray) -> float:
    """Variance across replicate estimates, as in ``MEANIT``.

    ``sum((r - mean(r)) ** 2) / (R - 1)``.
    """
    values = np.asarray(replicate_estimates, dtype="float64")
    if values.ndim != 1 or values.size < 2:
        raise ValueError("need two or more replicate estimates")
    if not np.isfinite(values).all():
        raise ValueError("replicate estimates must be finite")
    if (values == values[0]).all():
        return 0.0
    return float(np.var(values, ddof=1))


_WEIGHT_SCALES = ("stacked", "implicate")
_TOO_LARGE = "the weights sum to more than a float can hold"


def _implicate_weights(
    data: pd.DataFrame, weight: str, weight_scale: str, n_implicates: int
) -> np.ndarray:
    """Weights that sum to the population within each implicate."""
    if weight_scale not in _WEIGHT_SCALES:
        raise ValueError(f"weight_scale must be one of {_WEIGHT_SCALES}")
    if weight.lower() == "x42001" and weight_scale == "stacked":
        raise ValueError(
            "x42001 sums to the population within each implicate: pass "
            "weight_scale='implicate', or use wgt (x42001 / 5)"
        )
    weights = _check_weights(_floats(data[weight]), f"weights in {weight!r}")
    return weights * n_implicates if weight_scale == "stacked" else weights


def _implicate_set(data: pd.DataFrame, implicates: Iterable[int] | None) -> list[int]:
    """The implicates ``data`` stands for, whatever rows a filter left.

    Those named, or those the frame records, or all five when all five have
    rows. Anything else is ambiguous: a filter may have removed an implicate
    from a frame whose record a merge dropped.
    """
    present = set(implicates_present(data))
    recorded = recorded_implicates(data)
    if implicates is not None:
        chosen = sorted({int(i) for i in implicates})
        if recorded is not None and chosen != recorded:
            raise ValueError(
                f"implicates={chosen} contradicts the implicates {recorded} the "
                "frame records; use select_implicates to change them"
            )
    elif recorded is not None:
        chosen = recorded
    elif present == set(range(1, N_IMPLICATES + 1)):
        chosen = sorted(present)
    else:
        raise ValueError(
            f"data hold rows of implicates {sorted(present)} and record none "
            "(pandas merges and concatenations drop fedscf's record in "
            "DataFrame.attrs); pass implicates= to name the implicates the "
            "data stand for"
        )
    _check_no_stray(present, chosen)
    return chosen


def _check_no_stray(present: set[int], chosen: list[int]) -> None:
    stray = sorted(present - set(chosen))
    if stray:
        raise ValueError(
            f"data hold rows of implicate(s) {stray}, outside the implicates "
            f"{chosen} they are taken to stand for"
        )


def _one_wave(data: pd.DataFrame) -> set[int]:
    """The wave ``data`` come from, as :func:`fedscf.read.data_waves` tells it."""
    waves = data_waves(data)
    if len(waves) > 1:
        raise ValueError(
            f"data hold rows of waves {sorted(waves)}; estimate one wave at a "
            f"time, for example data[data.year == {max(waves)}]"
        )
    return waves


def _check_waves(waves: set[int], replicate_weights: pd.DataFrame) -> None:
    theirs = recorded_waves(replicate_weights)
    if waves and theirs and waves != theirs:
        raise ValueError(
            f"data are from wave {sorted(waves)} and the replicate weights "
            f"from {sorted(theirs)}"
        )


_REPLICATE_COLUMNS = [f"rw{i}" for i in range(1, N_REPLICATES + 1)]


def _check_replicate_frame(replicate_weights: pd.DataFrame) -> None:
    """Refuse replicate weights whose rows or columns cannot be trusted.

    Rows are matched to families by an index named ``yy1``, and every column
    is taken for a replicate. A frame that records it was read from the Fed's
    file, as :func:`fedscf.load_replicate_weights` and
    :func:`fedscf.read_replicate_weights` record, must have ``rw1``-``rw999``
    once each, in any order, and no other column. A frame without that
    record (pandas merges and concatenations drop it) is taken as it is.
    """
    index = replicate_weights.index
    if index.name != FAMILY_ID or not index.is_unique:
        raise ValueError(
            "replicate weights must have one row per family, indexed by family "
            f"in an index named {FAMILY_ID!r}, as load_replicate_weights returns "
            "them"
        )
    ids = [name for name in (FAMILY_ID, RECORD_ID) if name in replicate_weights]
    if ids:
        raise ValueError(
            f"replicate weights have identifier column(s) {ids}: every column "
            "is taken for a replicate"
        )
    fed = any(
        record.get("file") == "replicate_weights"
        for record in recorded_files(replicate_weights)
    )
    columns = replicate_weights.columns
    if fed and not (columns.is_unique and set(columns) == set(_REPLICATE_COLUMNS)):
        raise ValueError(
            "replicate weights from the Fed's file must have the columns rw1 to "
            f"rw{N_REPLICATES}, once each in any order, and no other (load them "
            "without raw=True)"
        )


def _replicate_matrix(
    families: np.ndarray, replicate_weights: pd.DataFrame
) -> np.ndarray:
    _check_replicate_frame(replicate_weights)
    positions = replicate_weights.index.get_indexer(families)
    if (positions < 0).any():
        raise KeyError(
            f"{int((positions < 0).sum())} families have no replicate weights"
        )
    matrix = replicate_weights.to_numpy(dtype="float64", na_value=np.nan)
    return _check_weights(matrix[positions], "replicate weights")


def estimate(
    data: pd.DataFrame,
    statistic: Statistic,
    replicate_weights: pd.DataFrame | None = None,
    *,
    weight: str = "wgt",
    weight_scale: str = "stacked",
    implicates: Iterable[int] | None = None,
) -> Estimate:
    """Estimate a statistic from SCF data with its standard error.

    Args:
        data: Rows from :func:`fedscf.load_summary`, :func:`fedscf.load_full`
            or :func:`fedscf.join`, holding two or more implicates. Filter the
            rows to estimate for a subpopulation; drop implicates only with
            :func:`fedscf.select_implicates`, which rescales ``wgt``.
        statistic: What to estimate, for example ``fedscf.mean("networth")``,
            or any function of ``(frame, weights)``.
        replicate_weights: The wave's :func:`fedscf.load_replicate_weights`,
            indexed by ``yy1`` with one column per replicate. Without it the
            sampling variance, and so the standard error, is NaN: an
            imputation-only standard error would understate the uncertainty.
        weight: The weight column.
        weight_scale: ``"stacked"`` (default) for a weight that sums to the
            population over all the frame's implicates together, as ``wgt``
            does: each implicate's weights are multiplied by the number of
            implicates. ``"implicate"`` for one that sums to the population
            within each implicate, as the full file's ``x42001`` does: used
            as it is.
        implicates: The implicates the data stand for. By default those
            recorded in ``data.attrs["fedscf"]`` by fedscf's readers, which a
            row filter does not change. A frame with no record (pandas merges
            and concatenations drop it) must hold rows of all five, or name
            them here. An implicate with no rows left is still counted: its
            total is zero, and a mean or quantile over it is undefined and
            raises.

    The statistic is evaluated once per implicate with that implicate's
    weights scaled to the population, and once per replicate on the first
    implicate's rows. A statistic that is undefined in some replicate (a
    subpopulation with no drawn family) raises, as ``MEANIT`` does.

    Rows of more than one wave raise: filter a :func:`fedscf.load` frame to
    one ``year`` first. The wave is read from a ``year`` column when the data
    have one, and otherwise from the record fedscf's readers keep in
    ``attrs``; replicate weights that record another wave raise. A frame with
    neither, such as :func:`fedscf.load_summary` rows after a merge, cannot
    be checked. Weights, main and replicate, must be finite and non-negative.
    """
    for column in (FAMILY_ID, "implicate", weight):
        if column not in data.columns:
            raise ValueError(f"data lacks column {column!r}")
    waves = _one_wave(data)
    chosen = _implicate_set(data, implicates)
    if len(chosen) < 2:
        raise ValueError("estimate needs two or more implicates to pool")
    membership = data["implicate"].to_numpy()
    weights = _implicate_weights(data, weight, weight_scale, len(chosen))
    per_implicate = []
    for implicate in chosen:
        rows = membership == implicate
        value = float(statistic(data.loc[rows], weights[rows]))
        if not math.isfinite(value):
            if rows.any():
                raise ValueError(f"statistic is not finite for implicate {implicate}")
            raise ValueError(
                f"statistic is not finite for implicate {implicate}, which has no "
                "rows: a row filter removed them all (drop implicates with "
                "select_implicates)"
            )
        per_implicate.append(value)
    if replicate_weights is None:
        return _combine(np.array(per_implicate), math.nan)
    if 1 not in chosen:
        raise ValueError(
            "replicate weights belong to the first implicate, which data lacks"
        )
    _check_waves(waves, replicate_weights)
    first = data.loc[membership == 1]
    matrix = _replicate_matrix(first[FAMILY_ID].to_numpy(), replicate_weights)
    replicates = np.array(
        [float(statistic(first, matrix[:, i])) for i in range(matrix.shape[1])]
    )
    undefined = int((~np.isfinite(replicates)).sum())
    if undefined:
        raise ValueError(
            f"statistic is undefined in {undefined} of {replicates.size} replicates"
        )
    return pool(per_implicate, replicate_variance(replicates))


@dataclass(frozen=True)
class MeanitResult:
    """What ``MEANIT`` prints: the mean and the median, each with its error."""

    mean: Estimate
    median: Estimate


def meanit(
    data: pd.DataFrame,
    column: str,
    replicate_weights: pd.DataFrame,
    *,
    where: np.ndarray | pd.Series | None = None,
    weight: str = "wgt",
    weight_scale: str = "stacked",
) -> MeanitResult:
    """The codebook's ``MEANIT`` macro: a variable's mean and median, with errors.

    The macro takes one of two branches:

    * ``where=None``, as without ``WHERE=``: one population, the main
      weight's total over the five implicates divided by five, divides the
      sums of every implicate and of every replicate, for the mean and for
      the cumulative weight share that locates the median. The mean sums that
      population in row order, as the macro does; the median sums it exactly,
      so that no tie depends on row order;
    * ``where=`` a boolean mask over ``data``'s rows, as with ``WHERE=``: the
      rows where it holds are kept and each implicate and each replicate is
      divided by its own weight total. This is :func:`estimate` on
      ``data[where]``: the same median, and the mean up to floating-point
      rounding. A Series is matched to the rows by label and must
      cover every row, with ``data``'s index holding no label twice; an
      array, by position.

    Rows where ``column`` is missing are left out, as the macro's note says.
    The median compares cumulative shares with one half exactly, as the
    macro does, and sums rows of equal value in order of weight, as
    :func:`weighted_quantile` does, where the macro takes them in data order.
    Without ``where``, it also divides by the exact sum, where the macro
    divides by the sum in data order. So the two can differ, with or without
    tied values, but only where a share lands within a rounding error of one
    half.

    For a subpopulation pass ``where`` rather than filtered rows: the macro
    warns that without ``WHERE=`` it assumes every implicate covers the whole
    population. The macro is written for the SCF's five implicates, and so is
    this.
    """
    for name in (FAMILY_ID, "implicate", weight, column):
        if name not in data.columns:
            raise ValueError(f"data lacks column {name!r}")
    waves = _one_wave(data)
    recorded = recorded_implicates(data)
    present = implicates_present(data)
    chosen = recorded if recorded is not None else present
    if chosen != list(range(1, N_IMPLICATES + 1)):
        raise ValueError(
            f"meanit needs all five implicates, as the macro does; have {chosen}"
        )
    _check_no_stray(set(present), chosen)
    _check_waves(waves, replicate_weights)
    wgt0 = _implicate_weights(data, weight, weight_scale, N_IMPLICATES)
    values = _floats(data[column])
    keep = ~np.isnan(values)
    if where is not None:
        keep &= _mask(where, data)
    values, wgt0 = values[keep], wgt0[keep]
    implic = data["implicate"].to_numpy()[keep]
    families = data[FAMILY_ID].to_numpy()[keep]
    # The medians compare shares with one half exactly, so they divide by the
    # same population summed exactly: a sum in row order can land a rounding
    # error either side of a tie. The means keep the macro's sum.
    half_of = _exact_sum(wgt0) / N_IMPLICATES if where is None else None
    common = wgt0.sum() / N_IMPLICATES if where is None else None

    means, medians = [], []
    for implicate in range(1, N_IMPLICATES + 1):
        rows = implic == implicate
        # Sorted by value, as PROC SORT leaves them, so the mean is summed in
        # the macro's order; the median sorts for itself.
        order = np.argsort(values[rows], kind="stable")
        x, w = values[rows][order], wgt0[rows][order]
        population = common if common is not None else w.sum()
        if not population > 0:
            raise ValueError(f"implicate {implicate} has no weight to average over")
        means.append(float(np.dot(x, w) / population))
        medians.append(_median(x, w, half_of, f"implicate {implicate}'s weights"))

    rows = implic == 1
    order = np.argsort(values[rows], kind="stable")
    x = values[rows][order]
    matrix = _replicate_matrix(families[rows][order], replicate_weights)
    population = common if common is not None else matrix.sum(axis=0)
    if not (np.asarray(population) > 0).all():
        raise ValueError("some replicate has no weight to average over")
    replicate_means = (x @ matrix) / population
    replicate_medians = np.array(
        [
            _median(x, matrix[:, i], half_of, "a replicate's weights")
            for i in range(matrix.shape[1])
        ]
    )
    return MeanitResult(
        mean=_combine(np.array(means), replicate_variance(replicate_means)),
        median=_combine(np.array(medians), replicate_variance(replicate_medians)),
    )


def _exact_sum(weights: np.ndarray) -> float:
    """The weights' exact sum, rounded once, or raise if no float can hold it."""
    try:
        return math.fsum(weights)
    except OverflowError:
        raise ValueError(_TOO_LARGE) from None


def _mask(where: np.ndarray | pd.Series, data: pd.DataFrame) -> np.ndarray:
    """``where`` as one boolean per row of ``data``, or raise.

    A Series is matched to ``data`` by label: it must hold every row's label
    once and no other, in any order, and ``data``'s labels must be unique.
    Anything else is matched by position. Either way the values must be
    booleans with none missing.
    """
    if isinstance(where, pd.Series):
        if not pd.api.types.is_bool_dtype(where.dtype) or where.isna().any():
            raise ValueError("where must hold booleans, none missing")
        if not data.index.is_unique:
            raise ValueError(
                "data's index repeats labels, so where cannot be matched to rows "
                "by label; pass a boolean array in data's row order instead"
            )
        if where.index.equals(data.index):
            return where.to_numpy(dtype=bool)
        if not (
            where.index.is_unique
            and data.index.is_unique
            and len(where) == len(data)
            and where.index.isin(data.index).all()
        ):
            raise ValueError(
                "where's index must hold each label of data's index once, and "
                "no other label"
            )
        return where.reindex(data.index).to_numpy(dtype=bool)
    mask = np.asarray(where)
    if mask.dtype != bool:
        raise ValueError("where must hold booleans")
    if mask.shape != (len(data),):
        raise ValueError("where must hold one boolean per row of data")
    return mask


def _median(x: np.ndarray, w: np.ndarray, population: float | None, what: str) -> float:
    """``IMP[MIN(LOC(IMP[,2]>=.5)),1]``, located as :func:`weighted_quantile` does."""
    positive = w > 0
    median = _first_reaching(x[positive], w[positive], 0.5, population)
    if median is None:
        raise ValueError(f"{what} never reach half the population")
    return median

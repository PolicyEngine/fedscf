"""Pooling, weighted statistics and the Fed's standard-error method.

Invariants:

* ``pool``: the pooled variance equals the sampling variance when the
  implicates agree, and never falls below it; the estimate is the mean of the
  implicate estimates and does not depend on their order;
* ``weighted_quantile``: the result is one of the values, is non-decreasing in
  ``q``, ignores the order of the rows, tied ones included, and a
  power-of-two scale of the weights that keeps them normal and their total
  finite, and compares shares with ``q`` exactly, as ``MEANIT`` does;
* ``estimate``: variances are non-negative, the result does not depend on row
  order, and a second call returns the same numbers; with whole-number
  ``x42001``, the weights each implicate is estimated with are ``x42001``
  exactly whichever implicates are kept; rows of two waves, and another
  wave's replicate weights, raise, whether the wave is recorded in ``attrs``
  or read from ``year``; a frame with no record of its implicates must hold
  all five or name them; replicate weights must be indexed by family, and a
  frame read from the Fed's file must hold ``rw1``-``rw999``;
* ``meanit`` with ``where`` locates the same median as ``estimate``, and
  refuses rows of an implicate outside the five;
* weights, main and replicate, are finite and non-negative or raise, and
  ``meanit``'s ``where`` is a boolean per row, matched by unique label.

Differential tests check :func:`fedscf.estimate` against a line-by-line
transcription of the codebook's ``MEANIT`` macro, :func:`fedscf.pool` against
``MISECOMP``, the quantile against NumPy's, and the replicate variance against
microdf's.
"""

from __future__ import annotations

import itertools
import math
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

import fedscf
from conftest import replicate_table, summary_table, synthetic_families, to_dta_bytes

finite = st.floats(-1e9, 1e9, allow_nan=False)
variance = st.floats(0, 1e12, allow_nan=False)


# --- pool --------------------------------------------------------------------


@settings(max_examples=300)
@given(value=finite, within=variance, m=st.integers(2, 10))
def test_pooled_variance_is_the_within_variance_when_implicates_agree(value, within, m):
    pooled = fedscf.pool([value] * m, [within] * m)
    assert pooled.imputation_variance == 0.0
    assert pooled.variance == within  # exactly, not approximately
    assert pooled.estimate == pytest.approx(value, rel=1e-12, abs=1e-12)
    assert fedscf.pool([value] * m, within).variance == within


@settings(max_examples=300)
@given(st.lists(st.tuples(finite, variance), min_size=2, max_size=8))
def test_pool_matches_rubins_formula_and_its_bounds(pairs):
    estimates = [pair[0] for pair in pairs]
    variances = [pair[1] for pair in pairs]
    m = len(pairs)
    pooled = fedscf.pool(estimates, variances)
    between = np.var(estimates, ddof=1)
    assert pooled.estimate == pytest.approx(np.mean(estimates), rel=1e-12, abs=1e-9)
    assert pooled.sampling_variance == pytest.approx(np.mean(variances), rel=1e-12)
    assert pooled.imputation_variance == pytest.approx(between, rel=1e-9, abs=1e-9)
    assert pooled.variance == pytest.approx(
        np.mean(variances) + (1 + 1 / m) * between, rel=1e-9, abs=1e-9
    )
    assert pooled.variance >= pooled.sampling_variance >= 0
    assert pooled.variance >= pooled.imputation_variance >= 0
    assert min(estimates) - 1e-6 <= pooled.estimate <= max(estimates) + 1e-6
    assert pooled.standard_error == math.sqrt(pooled.variance)
    assert pooled.n_implicates == m
    assert pooled.implicate_estimates == tuple(estimates)


@settings(max_examples=200)
@given(st.lists(st.tuples(finite, variance), min_size=2, max_size=8), st.randoms())
def test_pool_does_not_depend_on_implicate_order(pairs, random):
    shuffled = list(pairs)
    random.shuffle(shuffled)
    a = fedscf.pool(*zip(*pairs, strict=True))
    b = fedscf.pool(*zip(*shuffled, strict=True))
    assert a.estimate == pytest.approx(b.estimate, rel=1e-9, abs=1e-6)
    assert a.variance == pytest.approx(b.variance, rel=1e-9, abs=1e-6)


def misecomp(
    estimates: list[float], standard_errors: list[float]
) -> tuple[float, float]:
    """MACRO MISECOMP from the SCF codebook, transcribed for five implicates."""
    nimp = 5
    beta = 0.0
    sigma = 0.0
    st_ = 0.0
    for j in range(nimp):
        beta = estimates[j] + beta
        sigma = standard_errors[j] ** 2 + sigma
    beta = beta / nimp
    sigma = sigma / nimp
    for i in range(nimp):
        st_ = st_ + (beta - estimates[i]) ** 2
    sigma = math.sqrt(sigma + (1 + 1 / 5) * st_ / (5 - 1))
    return beta, sigma


@settings(max_examples=300)
@given(st.lists(st.tuples(finite, st.floats(0, 1e6)), min_size=5, max_size=5))
def test_pool_agrees_with_misecomp(pairs):
    estimates = [pair[0] for pair in pairs]
    errors = [pair[1] for pair in pairs]
    beta, sigma = misecomp(estimates, errors)
    pooled = fedscf.pool(estimates, [error**2 for error in errors])
    assert pooled.estimate == pytest.approx(beta, rel=1e-12, abs=1e-9)
    assert pooled.standard_error == pytest.approx(sigma, rel=1e-9, abs=1e-6)


def test_pool_refuses_malformed_input():
    with pytest.raises(ValueError, match="two or more"):
        fedscf.pool([1.0], [1.0])
    with pytest.raises(ValueError, match="one variance per estimate"):
        fedscf.pool([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="non-negative"):
        fedscf.pool([1.0, 2.0], [1.0, -1.0])
    with pytest.raises(ValueError, match="non-negative"):
        fedscf.pool([1.0, 2.0], math.nan)
    with pytest.raises(ValueError, match="finite"):
        fedscf.pool([1.0, math.inf], 1.0)


def test_replicate_variance_uses_the_meanit_divisor():
    values = [1.0, 2.0, 4.0, 9.0]
    mean = sum(values) / 4
    assert fedscf.replicate_variance(values) == pytest.approx(
        sum((v - mean) ** 2 for v in values) / 3
    )
    assert fedscf.replicate_variance([3.3] * 7) == 0.0
    with pytest.raises(ValueError):
        fedscf.replicate_variance([1.0])
    with pytest.raises(ValueError):
        fedscf.replicate_variance([1.0, math.nan])


# --- weighted statistics -----------------------------------------------------

values_and_weights = st.integers(1, 12).flatmap(
    lambda n: st.tuples(
        st.lists(finite, min_size=n, max_size=n),
        st.lists(st.integers(1, 20), min_size=n, max_size=n),
    )
)
quantiles = st.sampled_from([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])


@settings(max_examples=500)
@given(values_and_weights, quantiles)
def test_weighted_quantile_equals_the_quantile_of_the_expanded_sample(drawn, q):
    """A row of integer weight k counts as k rows."""
    values, weights = drawn
    expanded = np.repeat(values, weights)
    expected = np.quantile(expanded, q, method="inverted_cdf")
    assert fedscf.weighted_quantile(values, weights, q) == expected


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.0.0",
    reason="np.quantile takes weights from NumPy 2.0",
)
@settings(max_examples=500)
@given(values_and_weights, quantiles)
def test_weighted_quantile_agrees_with_numpy(drawn, q):
    values, weights = drawn
    expected = np.quantile(values, q, weights=weights, method="inverted_cdf")
    assert fedscf.weighted_quantile(values, weights, q) == expected


@settings(max_examples=300)
@given(values_and_weights, st.randoms())
def test_weighted_quantile_properties(drawn, random):
    values, weights = drawn
    results = [fedscf.weighted_quantile(values, weights, q) for q in (0.1, 0.5, 0.9, 1)]
    assert all(result in values for result in results)
    assert results == sorted(results)
    assert results[-1] == max(values)
    # Weights matter only in proportion (powers of two rescale exactly).
    scaled = [weight * 8 for weight in weights]
    assert fedscf.weighted_quantile(values, scaled, 0.5) == results[1]
    order = list(range(len(values)))
    random.shuffle(order)
    shuffled = fedscf.weighted_quantile(
        [values[i] for i in order], [weights[i] for i in order], 0.5
    )
    assert shuffled == results[1]
    # A row with no weight changes nothing.
    padded = fedscf.weighted_quantile([*values, -1e12], [*weights, 0], 0.5)
    assert padded == results[1]


def test_weighted_quantile_edge_cases():
    assert fedscf.weighted_quantile([1.0, 2.0, 3.0], [1, 1, 1], 0.5) == 2.0
    # The cumulative share reaches one half exactly at the second value.
    assert fedscf.weighted_quantile([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 1], 0.5) == 2.0
    assert math.isnan(fedscf.weighted_quantile([1.0, 2.0], [0, 0], 0.5))
    assert math.isnan(fedscf.weighted_quantile([1.0, math.nan], [1, 1], 0.5))
    assert fedscf.weighted_quantile([1.0, math.nan], [1, 0], 0.5) == 1.0
    for q in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            fedscf.weighted_quantile([1.0], [1.0], q)
    with pytest.raises(ValueError, match="non-negative"):
        fedscf.weighted_quantile([1.0, 2.0], [1.0, -1.0], 0.5)
    with pytest.raises(ValueError, match="aligned"):
        fedscf.weighted_quantile([1.0, 2.0], [1.0], 0.5)


@settings(max_examples=300)
@given(values_and_weights)
def test_weighted_mean_and_total(drawn):
    values, weights = drawn
    mean = fedscf.weighted_mean(values, weights)
    assert mean == pytest.approx(
        np.average(values, weights=weights), rel=1e-9, abs=1e-6
    )
    assert min(values) - 1e-6 <= mean <= max(values) + 1e-6
    total = fedscf.weighted_total(values, weights)
    assert total == pytest.approx(mean * sum(weights), rel=1e-9, abs=1e-3)
    assert fedscf.weighted_total([1.0] * len(weights), weights) == sum(weights)


def test_weighted_mean_of_no_weight_is_nan():
    assert math.isnan(fedscf.weighted_mean([1.0, 2.0], [0.0, 0.0]))


# --- estimate ----------------------------------------------------------------


@pytest.fixture(scope="module")
def scf(tmp_path_factory):
    """A synthetic wave read through the real readers."""
    directory = tmp_path_factory.mktemp("wave")
    families = synthetic_families(n_families=60, seed=7)
    (directory / "summary.dta").write_bytes(to_dta_bytes(summary_table(families)))
    (directory / "rw.dta").write_bytes(to_dta_bytes(replicate_table(families, seed=8)))
    data = fedscf.read_summary(directory / "summary.dta")
    data["owner"] = (data["networth"] > 100_000).astype(float)
    return data, fedscf.read_replicate_weights(directory / "rw.dta")


def meanit(
    data: pd.DataFrame,
    replicates: pd.DataFrame,
    column: str,
    where: np.ndarray | None = None,
):
    """MACRO MEANIT from the SCF codebook, transcribed, both branches.

    With ``where=None`` this is the macro called without ``WHERE=``: one
    population, ``POP=SUM(MDATA[,3])/5``, divides every implicate's and every
    replicate's sums. With a mask it is the macro's ``WHERE`` branch: each
    implicate is divided by its own weight total (``POP=SUM(IMP[,2])``) and
    each replicate by its own (``POP=MDATA[+,2:&LEN]``). Returns the mean and
    median over implicates and their combined standard deviations (``TVM``,
    ``TVD``).
    """
    keep = data[column].notna().to_numpy()  # WHERE (&VAR>.Z)
    if where is not None:
        keep = np.asarray(where, dtype=bool)  # WHERE (&WHERE)
    rows = data.loc[keep]
    wgt0 = rows["wgt"].to_numpy() * 5  # WGT0 = X42001
    values = rows[column].to_numpy()
    implic = rows["implicate"].to_numpy()
    if where is None:
        pop = wgt0.sum() / 5
    im = np.zeros(5)
    id_ = np.zeros(5)
    for i in range(1, 6):
        imp_values = values[implic == i]
        imp_weights = wgt0[implic == i]
        order = np.argsort(imp_values, kind="stable")  # PROC SORT; BY &VAR
        imp_values, imp_weights = imp_values[order], imp_weights[order]
        if where is not None:
            pop = imp_weights.sum()
        im[i - 1] = (imp_values * imp_weights).sum() / pop
        share = np.cumsum(imp_weights) / pop
        id_[i - 1] = imp_values[np.min(np.nonzero(share >= 0.5))]
    first = rows.loc[implic == 1].sort_values(column, kind="stable")
    mdata = replicates.loc[first["yy1"]].to_numpy()
    x = first[column].to_numpy()
    rm = np.zeros(mdata.shape[1])
    rd = np.zeros(mdata.shape[1])
    for r in range(mdata.shape[1]):
        replicate_pop = mdata[:, r].sum() if where is not None else pop
        rm[r] = (x * mdata[:, r]).sum() / replicate_pop
        share = np.cumsum(mdata[:, r]) / replicate_pop
        rd[r] = x[np.min(np.nonzero(share >= 0.5))]
    ivm = ((im - im.sum() / 5) ** 2).sum() / 4
    ivd = ((id_ - id_.sum() / 5) ** 2).sum() / 4
    n = rm.size
    rvm = ((rm - rm.sum() / n) ** 2).sum() / (n - 1)
    rvd = ((rd - rd.sum() / n) ** 2).sum() / (n - 1)
    tvm = math.sqrt((6 / 5) * ivm + rvm)
    tvd = math.sqrt((6 / 5) * ivd + rvd)
    return im.sum() / 5, id_.sum() / 5, tvm, tvd


@pytest.mark.parametrize("column", ["networth", "income"])
@pytest.mark.parametrize("subset", ["everyone", "owners"])
def test_estimate_agrees_with_meanits_where_branch(scf, column, subset):
    """``estimate`` on filtered rows is MEANIT called with WHERE=."""
    data, replicates = scf
    where = np.ones(len(data), bool) if subset == "everyone" else data["owner"] == 1
    imean, imedian, tvm, tvd = meanit(data, replicates, column, where=where)
    rows = data.loc[np.asarray(where)]
    mean = fedscf.estimate(rows, fedscf.mean(column), replicates)
    median = fedscf.estimate(rows, fedscf.median(column), replicates)
    assert mean.estimate == pytest.approx(imean, rel=1e-12)
    assert mean.standard_error == pytest.approx(tvm, rel=1e-10)
    assert median.estimate == pytest.approx(imedian, rel=1e-12)
    assert median.standard_error == pytest.approx(tvd, rel=1e-10)
    assert mean.standard_error > 0 and median.standard_error > 0


def test_estimate_variance_parts(scf):
    data, replicates = scf
    result = fedscf.estimate(data, fedscf.mean("networth"), replicates)
    assert result.n_implicates == 5 and len(result.implicate_estimates) == 5
    assert result.estimate == pytest.approx(np.mean(result.implicate_estimates))
    assert result.imputation_variance == pytest.approx(
        np.var(result.implicate_estimates, ddof=1)
    )
    assert result.variance == pytest.approx(
        result.sampling_variance + 1.2 * result.imputation_variance
    )
    assert result.variance >= result.sampling_variance > 0
    assert result.standard_error == math.sqrt(result.variance)


def test_estimate_is_deterministic_and_ignores_row_order(scf):
    data, replicates = scf
    for statistic in (
        fedscf.mean("networth"),
        fedscf.median("networth"),
        fedscf.total("income"),
        fedscf.ratio("income", "owner"),
    ):
        first = fedscf.estimate(data, statistic, replicates)
        assert fedscf.estimate(data, statistic, replicates) == first
        shuffled = data.sample(frac=1, random_state=0)
        reordered = fedscf.estimate(
            shuffled, statistic, replicates.sample(frac=1, random_state=1)
        )
        assert reordered.estimate == pytest.approx(first.estimate, rel=1e-12)
        assert reordered.variance == pytest.approx(first.variance, rel=1e-9)


def test_identical_implicates_have_no_imputation_variance(scf):
    data, replicates = scf
    first = data.loc[data["implicate"] == 1]
    copies = []
    for implicate in range(1, 6):
        copy = first.copy()
        copy["implicate"] = implicate
        copy["y1"] = copy["yy1"] * 10 + implicate
        copies.append(copy)
    same = pd.concat(copies, ignore_index=True)
    for statistic in (fedscf.mean("networth"), fedscf.median("networth")):
        result = fedscf.estimate(same, statistic, replicates)
        assert result.imputation_variance == 0.0
        assert result.variance == result.sampling_variance


@settings(max_examples=50, deadline=None)
@given(factor=st.floats(-1000, 1000).filter(lambda value: abs(value) > 1e-3))
def test_rescaling_a_variable_rescales_estimate_and_error(scf, factor):
    data, replicates = scf
    scaled = data.assign(networth=data["networth"] * factor)
    for make in (fedscf.mean, fedscf.total):
        base = fedscf.estimate(data, make("networth"), replicates)
        other = fedscf.estimate(scaled, make("networth"), replicates)
        assert other.estimate == pytest.approx(base.estimate * factor, rel=1e-9)
        assert other.standard_error == pytest.approx(
            base.standard_error * abs(factor), rel=1e-9
        )


def test_total_of_one_is_the_population_in_every_implicate(scf):
    data, replicates = scf
    ones = data.assign(one=1.0)
    result = fedscf.estimate(ones, fedscf.total("one"), replicates)
    # The fixture gives each implicate a weight total of one million.
    assert result.implicate_estimates == pytest.approx([1_000_000.0] * 5, rel=1e-9)
    assert result.estimate == pytest.approx(ones["wgt"].sum(), rel=1e-9)
    assert result.imputation_variance == pytest.approx(0.0, abs=1e-6)


def test_ratio_is_a_subgroup_mean_and_a_share(scf):
    data, replicates = scf
    owners = data.loc[data["owner"] == 1]
    data = data.assign(owner_income=data["income"] * data["owner"], one=1.0)
    by_ratio = fedscf.estimate(data, fedscf.ratio("owner_income", "owner"), replicates)
    by_filter = fedscf.estimate(owners, fedscf.mean("income"), replicates)
    assert by_ratio.estimate == pytest.approx(by_filter.estimate, rel=1e-12)
    assert by_ratio.standard_error == pytest.approx(by_filter.standard_error, rel=1e-9)
    share = fedscf.estimate(data, fedscf.ratio("owner", "one"), replicates)
    assert 0 < share.estimate < 1
    assert share.estimate == pytest.approx(
        fedscf.estimate(data, fedscf.mean("owner"), replicates).estimate, rel=1e-12
    )


def test_estimate_on_a_subset_of_implicates(scf):
    data, replicates = scf
    three = fedscf.select_implicates(data, [1, 2, 3])
    result = fedscf.estimate(three, fedscf.total("income"), replicates)
    full = fedscf.estimate(data, fedscf.total("income"), replicates)
    assert result.n_implicates == 3
    assert result.implicate_estimates == pytest.approx(
        full.implicate_estimates[:3], rel=1e-12
    )
    assert result.sampling_variance == pytest.approx(full.sampling_variance, rel=1e-12)
    assert result.variance == pytest.approx(
        result.sampling_variance + (1 + 1 / 3) * result.imputation_variance
    )


def test_without_replicate_weights_the_standard_error_is_unknown(scf):
    data, _ = scf
    result = fedscf.estimate(data, fedscf.mean("networth"))
    assert math.isfinite(result.estimate) and result.imputation_variance > 0
    assert math.isnan(result.sampling_variance) and math.isnan(result.standard_error)


def test_estimate_refuses_what_it_cannot_do(scf):
    data, replicates = scf
    mean = fedscf.mean("networth")
    with pytest.raises(ValueError, match="two or more implicates"):
        fedscf.estimate(fedscf.select_implicates(data, 1), mean, replicates)
    with pytest.raises(ValueError, match="first implicate"):
        fedscf.estimate(fedscf.select_implicates(data, [2, 3]), mean, replicates)
    # Filtering rows does not drop implicates; a mean over none is undefined.
    with pytest.raises(ValueError, match="no rows"):
        fedscf.estimate(data.loc[data["implicate"] == 1], mean, replicates)
    with pytest.raises(KeyError, match="no replicate weights"):
        fedscf.estimate(data, mean, replicates.iloc[1:])
    with pytest.raises(ValueError, match="lacks column"):
        fedscf.estimate(data.drop(columns="implicate"), mean, replicates)
    with pytest.raises(ValueError, match="not finite for implicate"):
        fedscf.estimate(data.assign(networth=math.nan), mean, replicates)
    # A subpopulation no replicate is sure to draw: one family.
    one_family = data.loc[data["yy1"] == data["yy1"].iloc[0]]
    with pytest.raises(ValueError, match="undefined in"):
        fedscf.estimate(one_family, mean, replicates)


def test_custom_statistics_are_plain_functions(scf):
    data, replicates = scf

    def gap(frame: pd.DataFrame, weights: np.ndarray) -> float:
        high = fedscf.weighted_quantile(frame["networth"], weights, 0.9)
        return high - fedscf.weighted_quantile(frame["networth"], weights, 0.5)

    result = fedscf.estimate(data, gap, replicates)
    assert result.estimate > 0 and result.standard_error > 0


def test_sampling_variance_agrees_with_microdf(scf):
    """A second implementation of replicate-weight variance."""
    mdf = pytest.importorskip("microdf")
    data, replicates = scf
    first = data.loc[data["implicate"] == 1]
    matrix = replicates.loc[first["yy1"]].to_numpy()
    n = matrix.shape[1]
    for name, statistic, ours in (
        ("mean", lambda s: s.mean(), fedscf.mean("networth")),
        ("total", lambda s: s.sum(), fedscf.total("networth")),
    ):
        series = mdf.MicroSeries(first["networth"].to_numpy(), weights=first["wgt"])
        # microdf's bootstrap divides by R; MEANIT divides by R - 1.
        theirs = mdf.replicate_variance(
            series, statistic, matrix, method="bootstrap", centering="replicate-mean"
        ) * (n / (n - 1))
        result = fedscf.estimate(data, ours, replicates)
        assert result.sampling_variance == pytest.approx(theirs, rel=1e-9), name


small_waves = st.integers(2, 5).flatmap(
    lambda n: st.tuples(
        st.just(n),
        st.lists(finite, min_size=5 * n, max_size=5 * n),
        st.lists(st.floats(0.5, 100), min_size=5 * n, max_size=5 * n),
        st.lists(st.floats(0.5, 100), min_size=4 * n, max_size=4 * n),
    )
)


@settings(max_examples=200, deadline=None)
@given(small_waves)
def test_estimate_invariants_on_arbitrary_small_waves(drawn):
    n, values, weights, replicate_values = drawn
    family = np.repeat(np.arange(1, n + 1), 5)
    implicate = np.tile(np.arange(1, 6), n)
    data = pd.DataFrame(
        {
            "yy1": family,
            "y1": family * 10 + implicate,
            "implicate": implicate,
            "wgt": weights,
            "x": values,
        }
    )
    replicates = pd.DataFrame(
        np.array(replicate_values).reshape(n, 4),
        index=pd.Index(np.arange(1, n + 1), name="yy1"),
    )
    for statistic in (fedscf.mean("x"), fedscf.median("x"), fedscf.total("x")):
        result = fedscf.estimate(data, statistic, replicates)
        assert result.sampling_variance >= 0 and result.imputation_variance >= 0
        assert result.variance >= result.sampling_variance
        assert math.isfinite(result.standard_error)
        assert fedscf.estimate(data, statistic, replicates) == result
    mean = fedscf.estimate(data, fedscf.mean("x"), replicates)
    assume(max(values) - min(values) < 1e9)
    assert min(values) - 1e-3 <= mean.estimate <= max(values) + 1e-3
    median = fedscf.estimate(data, fedscf.median("x"), replicates)
    # The median of each implicate is one of the values; their mean may round
    # past the largest by an ulp.
    spread = 1e-12 * max(abs(min(values)), abs(max(values)), 1.0)
    assert min(values) - spread <= median.estimate <= max(values) + spread


def test_identical_implicate_estimates_pool_to_that_value_exactly():
    pooled = fedscf.pool([0.11] * 5, 0.0)
    assert pooled.estimate == 0.11  # the mean of five 0.11s is 0.11000000000000001


# --- review of 05ae5ee: implicates, weight scale and MEANIT's two branches ---


def one_family() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One family, five implicates, wgt 2, x = 1, 1, 0, 0, 0; replicate weights 10."""
    data = pd.DataFrame(
        {
            "yy1": [7] * 5,
            "y1": [71, 72, 73, 74, 75],
            "implicate": [1, 2, 3, 4, 5],
            "wgt": [2.0] * 5,
            "x": [1.0, 1.0, 0.0, 0.0, 0.0],
        }
    )
    data.attrs["fedscf"] = {"implicates": [1, 2, 3, 4, 5]}
    replicates = pd.DataFrame(
        np.full((1, fedscf.N_REPLICATES), 10.0),
        index=pd.Index([7], name="yy1"),
        columns=[f"rw{i}" for i in range(1, fedscf.N_REPLICATES + 1)],
    )
    return data, replicates


def test_a_filter_that_empties_implicates_keeps_them_in_the_count():
    data, replicates = one_family()
    whole = fedscf.estimate(data, fedscf.total("x"), replicates)
    # Implicate totals 10, 10, 0, 0, 0: imputation variance 30, sampling 0.
    assert whole.estimate == 4.0
    assert whole.standard_error == pytest.approx(6.0, rel=1e-12)
    filtered = data.loc[data["x"] > 0]
    assert fedscf.estimate(filtered, fedscf.total("x"), replicates) == whole
    # A frame without provenance takes the implicates from the caller.
    bare = filtered.copy()
    bare.attrs = {}
    explicit = fedscf.estimate(
        bare, fedscf.total("x"), replicates, implicates=range(1, 6)
    )
    assert explicit == whole
    # A mean over an implicate with no rows is undefined.
    with pytest.raises(ValueError, match="no rows"):
        fedscf.estimate(filtered, fedscf.mean("x"), replicates)


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_filtering_rows_equals_zeroing_them(scf, drawn):
    """``estimate(data[mask], total(x)) == estimate(data, total(x * mask))``.

    This holds for any mask, including one that removes whole implicates.
    """
    data, replicates = scf
    emptied = drawn.draw(st.sets(st.integers(1, 5), max_size=4))
    keep_share = drawn.draw(st.floats(0.0, 1.0))
    seed = drawn.draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    mask = rng.uniform(size=len(data)) < keep_share
    mask &= ~data["implicate"].isin(emptied).to_numpy()
    filtered = fedscf.estimate(data.loc[mask], fedscf.total("income"), replicates)
    zeroed = fedscf.estimate(
        data.assign(income=data["income"] * mask), fedscf.total("income"), replicates
    )
    assert filtered.n_implicates == zeroed.n_implicates == 5
    assert filtered.implicate_estimates == pytest.approx(
        zeroed.implicate_estimates, rel=1e-9, abs=1e-3
    )
    assert filtered.variance == pytest.approx(zeroed.variance, rel=1e-9, abs=1e-3)


def test_estimate_refuses_implicates_the_data_do_not_belong_to(scf):
    data, replicates = scf
    total = fedscf.total("income")
    # The frame records five implicates.
    with pytest.raises(ValueError, match="contradicts"):
        fedscf.estimate(data, total, replicates, implicates=[1, 2])
    bare = data.copy()
    bare.attrs = {}
    with pytest.raises(ValueError, match="outside the implicates"):
        fedscf.estimate(bare, total, replicates, implicates=[1, 2])
    assert fedscf.estimate(bare, total, replicates, implicates=range(1, 6)) == (
        fedscf.estimate(data, total, replicates)
    )


def test_a_per_implicate_weight_must_say_so(scf):
    data, replicates = scf
    data = data.assign(x42001=data["wgt"] * 5)
    by_wgt = fedscf.estimate(data, fedscf.total("income"), replicates)
    with pytest.raises(ValueError, match="weight_scale"):
        fedscf.estimate(data, fedscf.total("income"), replicates, weight="x42001")
    by_x42001 = fedscf.estimate(
        data,
        fedscf.total("income"),
        replicates,
        weight="x42001",
        weight_scale="implicate",
    )
    assert by_x42001.estimate == pytest.approx(by_wgt.estimate, rel=1e-12)
    assert by_x42001.standard_error == pytest.approx(by_wgt.standard_error, rel=1e-12)
    with pytest.raises(ValueError, match="weight_scale"):
        fedscf.estimate(data, fedscf.total("income"), replicates, weight_scale="x")


def with_wave(frame: pd.DataFrame, provenance: object) -> pd.DataFrame:
    tagged = frame.copy()
    tagged.attrs = {"fedscf": provenance}
    return tagged


def test_replicate_weights_must_come_from_the_data_wave(scf):
    data, replicates = scf
    implicates = [1, 2, 3, 4, 5]
    data_2025 = with_wave(data, {"wave": 2025, "implicates": implicates})
    joined_2025 = with_wave(data, [{"wave": 2025, "implicates": implicates}] * 2)
    mean = fedscf.mean("income")
    for frame in (data_2025, joined_2025):
        with pytest.raises(ValueError, match="wave"):
            fedscf.estimate(frame, mean, with_wave(replicates, {"wave": 2022}))
        fedscf.estimate(frame, mean, with_wave(replicates, {"wave": 2025}))
    # Untagged inputs are taken as they are.
    fedscf.estimate(data_2025, mean, with_wave(replicates, {}))


def test_ratio_needs_a_masked_numerator_for_a_subgroup_mean():
    data = pd.DataFrame(
        {
            "yy1": [1, 1, 2, 2],
            "y1": [11, 12, 21, 22],
            "implicate": [1, 2, 1, 2],
            "wgt": [1.0] * 4,
            "income": [10.0, 10.0, 90.0, 90.0],
            "owner": [1.0, 1.0, 0.0, 0.0],
        }
    )
    both = [1, 2]
    unmasked = fedscf.estimate(data, fedscf.ratio("income", "owner"), implicates=both)
    assert unmasked.estimate == 100.0  # all income over owners' weight
    masked = data.assign(owner_income=data["income"] * data["owner"])
    within = fedscf.estimate(
        masked, fedscf.ratio("owner_income", "owner"), implicates=both
    )
    assert within.estimate == 10.0


@pytest.mark.parametrize("column", ["networth", "income"])
@pytest.mark.parametrize("subset", [None, "owners"])
def test_meanit_agrees_with_the_transcription(scf, column, subset):
    data, replicates = scf
    where = None if subset is None else (data["owner"] == 1).to_numpy()
    imean, imedian, tvm, tvd = meanit(data, replicates, column, where=where)
    result = fedscf.meanit(data, column, replicates, where=where)
    assert result.mean.estimate == pytest.approx(imean, rel=1e-12)
    assert result.median.estimate == pytest.approx(imedian, rel=1e-12)
    assert result.mean.standard_error == pytest.approx(tvm, rel=1e-10)
    assert result.median.standard_error == pytest.approx(tvd, rel=1e-10)


def test_without_where_meanit_divides_by_one_population(scf):
    """The branch MEANIT takes without WHERE= is not what ``estimate`` does."""
    data, replicates = scf
    common = fedscf.meanit(data, "networth", replicates)
    own = fedscf.estimate(data, fedscf.mean("networth"), replicates)
    assert common.mean.estimate == pytest.approx(own.estimate, rel=1e-12)
    # The fixture's replicate weights do not sum to the population.
    assert common.mean.sampling_variance != pytest.approx(
        own.sampling_variance, rel=1e-3
    )
    with_where = fedscf.meanit(
        data, "networth", replicates, where=np.ones(len(data), bool)
    )
    assert with_where.mean.standard_error == pytest.approx(
        own.standard_error, rel=1e-10
    )


def test_meanit_needs_all_five_implicates(scf):
    data, replicates = scf
    with pytest.raises(ValueError, match="five implicates"):
        fedscf.meanit(fedscf.select_implicates(data, [1, 2]), "income", replicates)


# --- review of f8af338 -------------------------------------------------------


def test_one_wave_of_a_stacked_load_takes_that_waves_replicates(synthetic_waves):
    stacked = fedscf.load([2022, 2025], "income")
    sample = stacked.loc[stacked["year"] == 2025]
    alone = fedscf.load(2025, "income")
    rw25 = fedscf.load_replicate_weights(2025)
    mean = fedscf.mean("income")
    expected = fedscf.estimate(alone, mean, rw25)
    assert fedscf.estimate(sample, mean, rw25) == expected
    # Thirty families are too few for MEANIT's single-population branch, in
    # which a replicate may not reach half the population; WHERE= is used.
    everyone = np.ones(len(alone), bool)
    assert fedscf.meanit(sample, "income", rw25, where=everyone) == fedscf.meanit(
        alone, "income", rw25, where=everyone
    )
    rw22 = fedscf.load_replicate_weights(2022)
    with pytest.raises(ValueError, match="wave"):
        fedscf.estimate(sample, mean, rw22)
    with pytest.raises(ValueError, match="wave"):
        fedscf.meanit(sample, "income", rw22, where=everyone)
    # Rows of two waves are never pooled, with replicate weights or without.
    for replicates in (None, rw22, rw25):
        with pytest.raises(ValueError, match="one wave"):
            fedscf.estimate(stacked, mean, replicates)
    for replicates in (rw22, rw25):
        with pytest.raises(ValueError, match="one wave"):
            fedscf.meanit(
                stacked, "income", replicates, where=np.ones(len(stacked), bool)
            )


def test_a_joined_load_takes_only_its_waves_replicates(synthetic_waves):
    """The reviewer's case: 2025 rows with 2022 replicate weights."""
    joined = fedscf.join(
        fedscf.load(2025, "income"),
        fedscf.read_full(fedscf.read.fetch_artifact(fedscf.artifact(2025, "full"))),
    )
    mean = fedscf.mean("income")
    with pytest.raises(ValueError, match="wave"):
        fedscf.estimate(joined, mean, fedscf.load_replicate_weights(2022))
    fedscf.estimate(joined, mean, fedscf.load_replicate_weights(2025))


def two_families() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Values 10 and 100, equal weights, five identical implicates."""
    data = pd.DataFrame(
        {
            "yy1": np.repeat([1, 2], 5),
            "y1": np.concatenate([np.arange(11, 16), np.arange(21, 26)]),
            "implicate": np.tile(np.arange(1, 6), 2),
            "wgt": [1.0] * 10,
            "value": np.repeat([10.0, 100.0], 5),
        }
    )
    replicates = pd.DataFrame(
        np.ones((2, fedscf.N_REPLICATES)) * 5,
        index=pd.Index([1, 2], name="yy1"),
        columns=[f"rw{i}" for i in range(1, fedscf.N_REPLICATES + 1)],
    )
    return data, replicates


def test_meanit_needs_a_where_that_covers_every_row():
    data, replicates = two_families()
    everyone = fedscf.meanit(data, "value", replicates)
    assert everyone.mean.estimate == 55.0
    with pytest.raises(ValueError, match="label"):
        fedscf.meanit(
            data, "value", replicates, where=pd.Series(True, index=data.index[:5])
        )
    with pytest.raises(ValueError, match="label"):
        fedscf.meanit(
            data, "value", replicates, where=pd.Series(True, index=data.index + 100)
        )
    # The same labels in another order are aligned to the data's.
    shuffled = pd.Series(data["yy1"] == 1, index=data.index)[::-1]
    by_label = fedscf.meanit(data, "value", replicates, where=shuffled)
    by_position = fedscf.meanit(
        data, "value", replicates, where=(data["yy1"] == 1).to_numpy()
    )
    assert by_label == by_position
    assert by_label.mean.estimate == 10.0


@pytest.mark.parametrize(
    "where",
    [
        np.ones(10),
        np.array([1.0] * 9 + [np.nan]),
        pd.Series([True] * 9 + [None], dtype="boolean"),
        pd.Series(np.ones(10)),
        np.ones(9, bool),
    ],
    ids=["ones", "nan", "nullable", "float-series", "short"],
)
def test_meanit_needs_a_boolean_where(where):
    data, replicates = two_families()
    with pytest.raises(ValueError, match="where"):
        fedscf.meanit(data, "value", replicates, where=where)


def three_families() -> pd.DataFrame:
    """The reviewer's case: a median that sits exactly at half the weight."""
    families = pd.DataFrame(
        {"yy1": [11, 12, 13], "x42001": [28.0, 1.0, 27.0], "value": [0, 100, 200]}
    )
    rows = families.loc[families.index.repeat(5)].reset_index(drop=True)
    rows["implicate"] = np.tile(np.arange(1, 6), 3)
    rows["y1"] = rows["yy1"] * 10 + rows["implicate"]
    rows["wgt"] = rows["x42001"] / 5
    rows.attrs["fedscf"] = {"implicates": [1, 2, 3, 4, 5]}
    return rows


def test_selecting_implicates_does_not_move_a_median_at_half():
    """Whole-number weights survive the rescaling exactly (see below)."""
    data = three_families()
    median = fedscf.median("value")
    assert fedscf.weighted_quantile([0, 100, 200], [28, 1, 27], 0.5) == 0
    for k in range(2, 6):
        for kept in itertools.combinations(range(1, 6), k):
            selected = fedscf.select_implicates(data, list(kept))
            assert fedscf.estimate(selected, median).estimate == 0, kept
            by_x42001 = fedscf.estimate(
                selected, median, weight="x42001", weight_scale="implicate"
            )
            assert by_x42001.estimate == 0, kept


identical_families = st.integers(1, 6).flatmap(
    lambda n: st.tuples(
        st.lists(
            st.one_of(st.integers(1, 40), st.integers(1, 2**31 - 1)),
            min_size=n,
            max_size=n,
        ),
        st.lists(finite, min_size=n, max_size=n),
    )
)


def test_every_whole_number_below_2_31_survives_the_rescaling():
    """``(x / 5) * 5`` and ``(x / 3) * 3`` round back to ``x``, for every such x.

    With halving and quartering exact, this is why whole-number weights reach
    ``estimate`` unchanged whichever implicates are kept (next test).
    """
    step = 2**22
    for start in range(0, 2**31, step):
        x = np.arange(max(start, 1), start + step, dtype=np.float64)
        assert ((x / 5) * 5 == x).all(), start
        assert ((x / 3) * 3 == x).all(), start


@settings(max_examples=300)
@given(
    identical_families,
    st.lists(st.integers(1, 5), min_size=2, max_size=5, unique=True),
)
@example(([28, 1, 27], [0.0, 100.0, 200.0]), [1, 2, 3])
def test_whole_number_weights_survive_any_selection_exactly(drawn, kept):
    """With whole-number x42001, estimate weighs each implicate by x42001 itself.

    ``wgt`` is ``x42001 / 5``; keeping ``k`` implicates gives ``(wgt * 5) / k``
    and ``estimate`` multiplies that by ``k``. For every whole number below
    2**31, ``(x / 5) * 5`` and ``(x / 3) * 3`` round back to ``x`` (the test
    above), and halving and quartering are exact, so the weights, and every
    statistic of them, do not depend on the selection.
    Exact ties at a quantile, which whole-number weights make common, stay
    ties.
    """
    weights, values = drawn
    n = len(weights)
    families = pd.DataFrame(
        {"yy1": np.arange(1, n + 1), "x42001": weights, "value": values}
    )
    rows = families.loc[families.index.repeat(5)].reset_index(drop=True)
    rows["implicate"] = np.tile(np.arange(1, 6), n)
    rows["wgt"] = rows["x42001"].astype(float) / 5
    rows.attrs["fedscf"] = {"implicates": [1, 2, 3, 4, 5]}
    selected = fedscf.select_implicates(rows, kept)
    seen = []

    def weights_used(frame, implicate_weights):
        seen.append(implicate_weights.copy())
        return 0.0

    fedscf.estimate(selected, weights_used)
    assert all((used == np.asarray(weights, float)).all() for used in seen)
    for q in (0.25, 0.5, 0.75):
        expected = fedscf.weighted_quantile(values, weights, q)
        result = fedscf.estimate(selected, fedscf.quantile("value", q))
        assert result.estimate == expected


@pytest.mark.parametrize(
    ("weights", "q"),
    [
        ([2_000_000_000_000, 1], 1.0),
        ([10**12, 10**12 + 1], 0.5),
        ([1, 10**13], 5e-13),
        ([2.0**60, 1.0], 1.0),  # the sum absorbs the last weight
    ],
)
def test_weighted_quantile_compares_shares_exactly(weights, q):
    """The reviewer's cases: a share short of q, however slightly, does not reach it."""
    assert fedscf.weighted_quantile([0.0, 100.0], weights, q) == 100.0


def test_a_share_of_exactly_q_reaches_it():
    assert fedscf.weighted_quantile([0, 100, 200], [28, 1, 27], 0.5) == 0
    assert fedscf.weighted_quantile([0, 100], [1, 3], 0.25) == 0


def test_missing_values_in_nullable_columns_are_left_out_by_meanit():
    data, replicates = two_families()
    data["value"] = data["value"].astype("Int64")
    with_na = data.copy()
    with_na.loc[0, "value"] = pd.NA
    with_nan = with_na.astype({"value": "float64"})
    assert fedscf.meanit(with_na, "value", replicates) == fedscf.meanit(
        with_nan, "value", replicates
    )
    # estimate keeps missing values, so a mean over them is undefined.
    with pytest.raises(ValueError, match="not finite"):
        fedscf.estimate(with_na, fedscf.mean("value"), replicates)
    assert fedscf.estimate(data, fedscf.mean("value"), replicates).estimate == 55.0
    assert (
        fedscf.estimate(
            data.astype({"wgt": "Float64"}), fedscf.mean("value"), replicates
        ).estimate
        == 55.0
    )
    series = pd.Series([1, pd.NA], dtype="Int64")
    assert math.isnan(fedscf.weighted_mean(series, [1.0, 1.0]))
    assert math.isnan(fedscf.weighted_quantile(series, [1.0, 1.0], 0.5))


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_weights_must_be_finite_and_non_negative_everywhere(bad):
    data, replicates = two_families()
    negative = data.assign(wgt=[2.0] * 5 + [bad] * 5)
    with pytest.raises(ValueError, match="non-negative"):
        fedscf.meanit(negative, "value", replicates)
    with pytest.raises(ValueError, match="non-negative"):
        fedscf.estimate(negative, fedscf.mean("value"), replicates)
    damaged = replicates.copy()
    damaged.iloc[1, 3] = bad
    with pytest.raises(ValueError, match="non-negative"):
        fedscf.meanit(data, "value", damaged)
    # A statistic that does not check its weights is protected too.
    total_weight = lambda frame, weights: float(np.sum(weights))  # noqa: E731
    with pytest.raises(ValueError, match="non-negative"):
        fedscf.estimate(data, total_weight, damaged)


# --- review of d64c668: what pandas operations lose --------------------------


def test_waves_are_read_from_year_when_a_merge_drops_attrs(synthetic_waves):
    """The reviewer's case: a lookup merge on year, then another wave's weights."""
    data = fedscf.load(2025, "income")
    merged = data.merge(
        pd.DataFrame({"year": [2025], "cpi": [4789]}),
        on="year",
        validate="many_to_one",
    )
    assert merged.attrs == {}
    rw22 = fedscf.load_replicate_weights(2022)
    rw25 = fedscf.load_replicate_weights(2025)
    mean = fedscf.mean("income")
    everyone = np.ones(len(merged), bool)
    with pytest.raises(ValueError, match="wave"):
        fedscf.estimate(merged, mean, rw22)
    with pytest.raises(ValueError, match="wave"):
        fedscf.meanit(merged, "income", rw22, where=everyone)
    assert fedscf.estimate(merged, mean, rw25) == fedscf.estimate(data, mean, rw25)


def test_a_concatenation_of_two_waves_is_refused(synthetic_waves):
    both = pd.concat(
        [fedscf.load(2022, "income"), fedscf.load(2025, "income")],
        ignore_index=True,
    )
    assert both.attrs == {}
    with pytest.raises(ValueError, match="one wave"):
        fedscf.estimate(both, fedscf.mean("income"))


def test_an_empty_year_column_is_not_a_wave(synthetic_waves):
    """year asked of load_summary comes back empty: the files have no such variable."""
    data = fedscf.load_summary(2025, ["year", "income"], on_missing="nan")
    assert data["year"].isna().all()
    rw25 = fedscf.load_replicate_weights(2025)
    fedscf.estimate(data, fedscf.mean("income"), rw25)
    with pytest.raises(ValueError, match="wave"):
        fedscf.estimate(
            data, fedscf.mean("income"), fedscf.load_replicate_weights(2022)
        )


@pytest.mark.parametrize("year", [[2025.5], [np.nan, 2025.0], ["2025"]])
def test_a_year_that_is_not_a_whole_survey_year_raises(year):
    data, replicates = two_families()
    data["year"] = (year * len(data))[: len(data)]
    with pytest.raises(ValueError, match="year"):
        fedscf.estimate(data, fedscf.mean("value"), replicates)


@pytest.mark.parametrize(
    "transform",
    [
        lambda rw: rw.reset_index(drop=True),
        lambda rw: rw.reset_index(),
        lambda rw: rw.assign(extra=1.0),
        lambda rw: rw.iloc[:, :-1],
        lambda rw: pd.concat([rw, rw.iloc[:1]]),
    ],
    ids=["index-dropped", "index-as-column", "extra-column", "short", "repeated"],
)
def test_replicate_weights_must_keep_their_family_index_and_columns(
    synthetic_waves, transform
):
    """The reviewer's case: a reset index matched weights to other families."""
    data = fedscf.load(2025, "income")
    rw = fedscf.load_replicate_weights(2025)
    with pytest.raises(ValueError, match="replicate weights"):
        fedscf.estimate(data, fedscf.mean("income"), transform(rw))


def test_raw_replicate_weights_are_refused(synthetic_waves):
    data = fedscf.load(2025, "income")
    raw = fedscf.load_replicate_weights(2025, raw=True)
    with pytest.raises(ValueError, match="raw"):
        fedscf.estimate(data, fedscf.mean("income"), raw)


def test_a_merge_cannot_hide_an_implicate_a_filter_removed():
    """The reviewer's case: attrs lost to a merge, then a filter empties implicates."""
    data, replicates = one_family()
    lookup = pd.DataFrame({"yy1": [7], "region": ["west"]})
    merged = data.merge(lookup, on="yy1", validate="many_to_one")
    assert merged.attrs == {}
    filtered = merged.loc[merged["x"] > 0]
    total = fedscf.total("x")
    with pytest.raises(ValueError, match="implicates="):
        fedscf.estimate(filtered, total, replicates)
    named = fedscf.estimate(filtered, total, replicates, implicates=range(1, 6))
    expected = fedscf.estimate(data.loc[data["x"] > 0], total, replicates)
    assert (named.estimate, named.standard_error) == (4.0, 6.0)
    assert named == expected
    with pytest.raises(ValueError, match="records none"):
        fedscf.select_implicates(filtered, [1, 2])


def test_meanit_refuses_where_by_label_when_labels_repeat():
    """The reviewer's case: equal indexes of repeated labels in another order."""
    data, replicates = two_families()
    data = data.set_index("implicate", drop=False)
    mask = data["yy1"].eq(1)
    reordered = data.sort_values("yy1", ascending=False, kind="stable")
    with pytest.raises(ValueError, match="repeats labels"):
        fedscf.meanit(reordered, "value", replicates, where=mask)
    with pytest.raises(ValueError, match="repeats labels"):
        fedscf.meanit(data, "value", replicates, where=mask)
    by_position = fedscf.meanit(data, "value", replicates, where=mask.to_numpy())
    assert by_position.mean.estimate == 10.0


# --- review of 5cdb203: ties, one median rule, and what 5cdb203 refused -----

#: Few distinct values, so rows tie, and fractional weights, whose sums depend
#: on the order they are added in.
tied_values_and_weights = st.integers(2, 10).flatmap(
    lambda n: st.tuples(
        st.lists(st.sampled_from([0.0, 1.0, 2.0, 100.0]), min_size=n, max_size=n),
        st.lists(
            st.sampled_from([0.01, 0.02, 0.03, 0.1, 0.12, 0.3, 0.6, 0.7, 0.8]),
            min_size=n,
            max_size=n,
        ),
    )
)


@settings(max_examples=500)
@example(([0.0, 0.0, 0.0, 100.0], [0.6, 0.1, 0.1, 0.8]), [2, 1, 0, 3])
@given(
    tied_values_and_weights,
    st.permutations(range(10)),
)
def test_weighted_quantile_ignores_the_order_of_tied_rows(drawn, permutation):
    """The reviewer's case: reordering three tied zeros moved the median."""
    values, weights = drawn
    order = [i for i in permutation if i < len(values)]
    for q in (0.25, 0.5, 0.75):
        assert fedscf.weighted_quantile(
            [values[i] for i in order], [weights[i] for i in order], q
        ) == fedscf.weighted_quantile(values, weights, q)


def identical_implicates(values: list[float], weights: list[float]):
    """Families with these values and wgt, five identical implicates, and
    replicate weights equal to the main weight."""
    n = len(values)
    data = pd.DataFrame(
        {
            "yy1": np.repeat(np.arange(1, n + 1), 5),
            "y1": np.repeat(np.arange(1, n + 1), 5) * 10 + np.tile(np.arange(1, 6), n),
            "implicate": np.tile(np.arange(1, 6), n),
            "wgt": np.repeat(weights, 5),
            "value": np.repeat(values, 5),
        }
    )
    data.attrs["fedscf"] = {"implicates": [1, 2, 3, 4, 5]}
    replicates = pd.DataFrame(
        np.repeat(5 * np.asarray(weights)[:, None], fedscf.N_REPLICATES, axis=1),
        index=pd.Index(np.arange(1, n + 1), name="yy1"),
        columns=[f"rw{i}" for i in range(1, fedscf.N_REPLICATES + 1)],
    )
    return data, replicates


@settings(max_examples=40, deadline=None)
@example(
    (
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        [0.01, 0.01, 0.01, 0.03, 0.02, 0.01, 0.03, 0.12],
    ),
    0,
)
@given(tied_values_and_weights, st.integers(0, 2**32 - 1))
def test_estimate_and_meanit_locate_the_same_median(drawn, seed):
    """The reviewer's case: estimate gave 6 and meanit with where= gave 7."""
    data, replicates = identical_implicates(*drawn)
    everyone = np.ones(len(data), bool)
    median = fedscf.estimate(data, fedscf.median("value"), replicates)
    by_macro = fedscf.meanit(data, "value", replicates, where=everyone).median
    assert by_macro == median
    shuffled = data.iloc[np.random.default_rng(seed).permutation(len(data))]
    assert fedscf.estimate(shuffled, fedscf.median("value"), replicates) == median
    assert fedscf.meanit(shuffled, "value", replicates, where=everyone).median == median


def test_meanit_refuses_rows_of_an_implicate_outside_the_five():
    """The reviewer's case: a stray implicate 6 added to the denominator only."""
    data, replicates = two_families()
    data = fedscf.select_implicates(data, range(1, 6))
    data.loc[9, "implicate"] = 6
    for call in (
        lambda: fedscf.meanit(data, "value", replicates),
        lambda: fedscf.estimate(data, fedscf.mean("value"), replicates),
    ):
        with pytest.raises(ValueError, match=r"implicate\(s\) \[6\]"):
            call()


@pytest.mark.parametrize("missing", [np.nan, None, pd.NA])
def test_a_year_column_with_no_value_is_ignored_in_any_missing_form(missing):
    """The reviewer's case: pd.NA and None were refused as text."""
    data, replicates = two_families()
    expected = fedscf.estimate(data, fedscf.mean("value"), replicates)
    with_year = data.assign(year=missing)
    assert fedscf.estimate(with_year, fedscf.mean("value"), replicates) == expected
    assert fedscf.meanit(with_year, "value", replicates) == fedscf.meanit(
        data, "value", replicates
    )


def test_replicate_weights_read_directly_are_checked_as_loaded_ones(scf):
    """The reviewer's case: read_replicate_weights recorded nothing, so a
    truncated or padded Fed frame went unchecked."""
    data, replicates = scf
    assert replicates.attrs["fedscf"]["file"] == "replicate_weights"
    mean = fedscf.mean("networth")
    for broken in (replicates.iloc[:, :2], replicates.assign(extra=1.0)):
        with pytest.raises(ValueError, match="rw1 to rw999"):
            fedscf.estimate(data, mean, broken)
        with pytest.raises(ValueError, match="rw1 to rw999"):
            fedscf.meanit(data, "networth", broken)


def test_replicate_columns_may_come_in_any_order(scf):
    """The reviewer's case: sort_index(axis=1) keeps every replicate."""
    data, replicates = scf
    reordered = replicates.sort_index(axis=1)
    assert list(reordered.columns) != list(replicates.columns)
    for statistic in (fedscf.mean("networth"), fedscf.median("networth")):
        expected = fedscf.estimate(data, statistic, replicates)
        result = fedscf.estimate(data, statistic, reordered)
        assert result.estimate == expected.estimate
        assert result.variance == pytest.approx(expected.variance, rel=1e-12)
    expected = fedscf.meanit(data, "networth", replicates)
    result = fedscf.meanit(data, "networth", reordered)
    assert result.median == expected.median
    assert result.mean.variance == pytest.approx(expected.mean.variance, rel=1e-12)
    duplicated = replicates.rename(columns={"rw2": "rw1"})
    with pytest.raises(ValueError, match="rw1 to rw999"):
        fedscf.estimate(data, statistic, duplicated)


@pytest.mark.parametrize("q", [0.5, 0.99999999, 1.0])
def test_weights_whose_total_overflows_raise(q):
    """The reviewers' cases: doubling finite weights overflowed the sum, and
    q = 1 returned the largest value without checking it."""
    assert fedscf.weighted_quantile([0.0, 100.0], [4e307, 8e307], q) == 100.0
    with pytest.raises(ValueError, match="sum"):
        fedscf.weighted_quantile([0.0, 100.0], [8e307, 1.6e308], q)


def test_selection_keeps_each_implicates_quantile_not_the_pooled_one():
    """The reviewer's case: the pooled median is a mean over the kept implicates."""
    data = pd.DataFrame(
        {
            "yy1": [1] * 5,
            "y1": [11, 12, 13, 14, 15],
            "implicate": [1, 2, 3, 4, 5],
            "wgt": [1.0] * 5,
            "value": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    data.attrs["fedscf"] = {"implicates": [1, 2, 3, 4, 5]}
    median = fedscf.median("value")
    every = fedscf.estimate(data, median)
    kept = fedscf.estimate(fedscf.select_implicates(data, [1, 2]), median)
    assert kept.implicate_estimates == every.implicate_estimates[:2]
    assert (every.estimate, kept.estimate) == (3.0, 1.5)


# --- closure check of 5596a0d ------------------------------------------------


@settings(max_examples=200, deadline=None)
@example(([0.0, 0.0, 0.0, 100.0], [0.02, 0.22, 0.01, 0.25]), [1, 0, 2, 3])
@given(tied_values_and_weights, st.permutations(range(10)))
def test_meanit_without_where_ignores_the_order_of_tied_families(drawn, permutation):
    """The reviewer's case: swapping two tied families moved the median from
    0 to 100, because the common population was summed in row order."""
    data, replicates = identical_implicates(*drawn)
    families = [i for i in permutation if i < len(drawn[0])]
    rows = np.concatenate([np.arange(5 * i, 5 * i + 5) for i in families])
    expected = fedscf.meanit(data, "value", replicates)
    result = fedscf.meanit(data.iloc[rows], "value", replicates)
    assert result.median == expected.median
    assert result.mean.estimate == pytest.approx(expected.mean.estimate, rel=1e-12)


@pytest.mark.parametrize("label", [5.5, 0.5, math.nan, Decimal("5.5"), Decimal("NaN")])
def test_an_implicate_that_is_not_a_whole_number_raises(label):
    """The reviewer's case: 5.5 was truncated to 5 for the check and counted
    as itself everywhere else, so meanit gave 45 and estimate 46."""
    data, replicates = two_families()
    dtype = object if isinstance(label, Decimal) else float
    data = fedscf.select_implicates(data, range(1, 6)).astype({"implicate": dtype})
    data.loc[9, "implicate"] = label
    for call in (
        lambda: fedscf.meanit(data, "value", replicates),
        lambda: fedscf.estimate(data, fedscf.mean("value"), replicates),
    ):
        with pytest.raises(ValueError, match="not a whole number"):
            call()


@pytest.mark.parametrize("dtype", ["int16", "float64", "Int64", object, "category"])
def test_whole_implicate_labels_are_read_whatever_their_type(dtype):
    """Object and categorical labels were accepted before the check above."""
    data, replicates = two_families()
    data = fedscf.select_implicates(data, range(1, 6))
    expected = fedscf.meanit(data, "value", replicates)
    typed = data.astype({"implicate": dtype})
    assert fedscf.meanit(typed, "value", replicates) == expected
    mean = fedscf.mean("value")
    assert fedscf.estimate(typed, mean, replicates) == fedscf.estimate(
        data, mean, replicates
    )


# --- final review of 1a66a94 -------------------------------------------------


def test_whole_decimal_implicate_labels_are_read():
    """The reviewer's case: Decimal('1') was refused as not a whole number."""
    data, replicates = two_families()
    data = fedscf.select_implicates(data, range(1, 6))
    typed = data.assign(implicate=[Decimal(int(i)) for i in data["implicate"]])
    assert typed["implicate"].dtype == object
    assert fedscf.meanit(typed, "value", replicates) == fedscf.meanit(
        data, "value", replicates
    )
    mean = fedscf.mean("value")
    assert fedscf.estimate(typed, mean, replicates) == fedscf.estimate(
        data, mean, replicates
    )


@pytest.mark.parametrize("where", [None, "every row"])
def test_meanit_weights_whose_total_overflows_raise_a_value_error(where):
    """The reviewer's case: without ``where`` the exact sum raised an
    OverflowError of its own."""
    data, replicates = identical_implicates([1.0, 2.0, 3.0], [4e306] * 3)
    if where is not None:  # each implicate has its own total, so it must overflow
        data["wgt"] *= 5
        where = np.ones(len(data), dtype=bool)
    with pytest.raises(ValueError, match="more than a float can hold"):
        fedscf.meanit(data, "value", replicates, where=where)


def test_a_replicate_label_of_another_type_gets_the_schema_error():
    """The reviewer's case: an integer label among the rw names raised a
    TypeError from sorting instead of naming the columns required."""
    data, replicates = identical_implicates([1.0, 2.0], [0.5, 0.5])
    replicates.attrs["fedscf"] = {"file": "replicate_weights"}
    renamed = replicates.rename(columns={"rw1": 0})
    for call in (
        lambda: fedscf.meanit(data, "value", renamed),
        lambda: fedscf.estimate(data, fedscf.mean("value"), renamed),
    ):
        with pytest.raises(ValueError, match="rw1 to rw999"):
            call()

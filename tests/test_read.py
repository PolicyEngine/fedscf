"""Readers, implicate handling and the summary/full join, on synthetic files.

Invariants:

* ``implicate == y1 - yy1 * 10`` is in 1..5 for every row, whatever integer
  width the identifiers are stored in;
* selecting ``k`` of ``n`` recorded implicates multiplies ``wgt`` by
  ``n / k``, which keeps the weight total when implicates carry equal totals,
  and selections compose; a frame that records none must hold all five;
* identifiers are whole numbers stored as numbers, or the reader raises;
* ``load`` refuses a wave asked for twice;
* the join is a bijection on ``(yy1, y1)`` or it raises, keeps one provenance
  record per input, and refuses frames of two waves;
* reading the same file twice gives equal frames.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fedscf
from conftest import (
    full_table,
    replicate_table,
    summary_table,
    synthetic_families,
    to_dta_bytes,
)
from fedscf.read import N_IMPLICATES, N_REPLICATES

STANDARD = ["yy1", "y1", "implicate", "wgt"]


def write(tmp_path, table: pd.DataFrame, name: str = "file.dta"):
    path = tmp_path / name
    path.write_bytes(to_dta_bytes(table))
    return path


def test_summary_has_the_standard_layout(summary_path, families):
    frame = fedscf.read_summary(summary_path)
    assert list(frame.columns) == [*STANDARD, "networth", "income"]
    assert [str(frame[name].dtype) for name in STANDARD] == [
        "int64",
        "int64",
        "int64",
        "float64",
    ]
    assert len(frame) == len(families)
    assert (frame["implicate"] == frame["y1"] - frame["yy1"] * 10).all()
    assert sorted(frame["implicate"].unique()) == [1, 2, 3, 4, 5]
    assert isinstance(frame.index, pd.RangeIndex)
    np.testing.assert_array_equal(frame["networth"], families["networth"])


def test_identifiers_survive_16_bit_storage(summary_path, families):
    """The fixture's yy1 is int16 and exceeds 3,276, as the Fed's does.

    Multiplying it by ten in its own width wraps around, which is the bug the
    readers avoid by widening first.
    """
    assert families["yy1"].dtype == np.int16 and families["yy1"].max() > 3276
    narrow = families["yy1"].to_numpy()
    with np.errstate(over="ignore"):
        naive = families["y1"].to_numpy() - narrow * np.int16(10)
    assert (naive == 1).sum() < len(families) // N_IMPLICATES
    frame = fedscf.read_summary(summary_path)
    assert (frame["implicate"] == 1).sum() == len(families) // N_IMPLICATES


@settings(max_examples=200, deadline=None)
@given(
    family=st.integers(1, 32_767),
    implicate=st.integers(1, 5),
    family_type=st.sampled_from([np.int16, np.int32, np.int64]),
)
def test_implicate_is_recovered_for_any_family_id(family, implicate, family_type):
    raw = pd.DataFrame(
        {
            "yy1": np.array([family] * N_IMPLICATES, dtype=family_type),
            "y1": np.array(
                [family * 10 + i for i in range(1, N_IMPLICATES + 1)], dtype=np.int32
            ),
        }
    )
    from fedscf.read import _with_implicate

    frame = _with_implicate(raw, pd.Series(np.ones(N_IMPLICATES)), [])
    assert frame["implicate"].tolist() == [1, 2, 3, 4, 5]
    assert frame.loc[implicate - 1, "y1"] == family * 10 + implicate


def test_column_subset_and_case(summary_path):
    frame = fedscf.read_summary(summary_path, ["INCOME", "networth", "income"])
    assert list(frame.columns) == [*STANDARD, "income", "networth"]
    single = fedscf.read_summary(summary_path, "networth")
    assert list(single.columns) == [*STANDARD, "networth"]
    # Standard columns are not repeated when asked for by name.
    again = fedscf.read_summary(summary_path, ["wgt", "y1", "implicate", "income"])
    assert list(again.columns) == [*STANDARD, "income"]


def test_missing_columns_raise_or_come_back_empty(summary_path):
    with pytest.raises(KeyError, match="mpsave"):
        fedscf.read_summary(summary_path, ["networth", "mpsave"])
    frame = fedscf.read_summary(summary_path, ["networth", "mpsave"], on_missing="nan")
    assert frame["mpsave"].isna().all() and frame["networth"].notna().all()
    with pytest.raises(ValueError, match="on_missing"):
        fedscf.read_summary(summary_path, on_missing="skip")


def test_1989_identifier_names_are_translated(tmp_path, families):
    table = summary_table(families).rename(columns={"y1": "x1", "yy1": "xx1"})
    frame = fedscf.read_summary(write(tmp_path, table))
    assert list(frame.columns)[:4] == STANDARD
    np.testing.assert_array_equal(frame["yy1"], families["yy1"])
    upper = full_table(families, upper=True).rename(columns={"Y1": "X1", "YY1": "XX1"})
    full = fedscf.read_full(write(tmp_path, upper, "full.dta"), ["x5729"])
    np.testing.assert_array_equal(full["y1"], families["y1"])


def test_full_file_weight_is_x42001_over_five(full_path, families):
    frame = fedscf.read_full(full_path, ["X5729"])
    assert list(frame.columns) == [*STANDARD, "x5729"]
    np.testing.assert_array_equal(frame["wgt"], families["x42001"] / N_IMPLICATES)
    everything = fedscf.read_full(full_path)
    assert list(everything.columns) == [*STANDARD, "x42001", "x5729", "x3014"]


def test_summary_and_full_weights_are_the_same(summary_path, full_path):
    summary = fedscf.read_summary(summary_path, [])
    full = fedscf.read_full(full_path, [])
    np.testing.assert_array_equal(summary["wgt"], full["wgt"])


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda t: t.assign(y1=t["y1"] + 5), "implicate number"),
        (lambda t: t.iloc[:-1], "implicates"),
        (lambda t: pd.concat([t, t.iloc[[0]]]), "repeats"),
    ],
)
def test_malformed_identifiers_are_refused(tmp_path, families, damage, message):
    table = damage(summary_table(families))
    with pytest.raises(ValueError, match=message):
        fedscf.read_summary(write(tmp_path, table))


def test_files_without_identifiers_or_weight_are_refused(tmp_path, families):
    table = summary_table(families)
    with pytest.raises(ValueError, match="wgt"):
        fedscf.read_summary(write(tmp_path, table.drop(columns="wgt")))
    with pytest.raises(ValueError, match="yy1"):
        fedscf.read_summary(write(tmp_path, table.drop(columns="yy1")))
    with pytest.raises(ValueError, match="x42001"):
        fedscf.read_full(write(tmp_path, table))


def test_names_that_collide_after_case_folding_are_refused(tmp_path, families):
    table = summary_table(families).assign(x1=1)
    with pytest.raises(ValueError, match="collide"):
        fedscf.read_summary(write(tmp_path, table))


def test_reading_is_deterministic(summary_path, full_path, replicate_path):
    for reader, path in (
        (fedscf.read_summary, summary_path),
        (fedscf.read_full, full_path),
        (fedscf.read_replicate_weights, replicate_path),
    ):
        pd.testing.assert_frame_equal(reader(path), reader(path))


# --- implicate selection -----------------------------------------------------


def test_reader_and_select_implicates_agree(summary_path):
    everything = fedscf.read_summary(summary_path)
    for keep in (1, [2], [1, 3], range(1, 6)):
        pd.testing.assert_frame_equal(
            fedscf.read_summary(summary_path, implicates=keep),
            fedscf.select_implicates(everything, keep),
        )


def test_selecting_implicates_keeps_the_population(summary_path):
    everything = fedscf.read_summary(summary_path)
    total = everything["wgt"].sum()
    for keep in ([1], [5], [2, 4], [1, 2, 3], [1, 2, 3, 4, 5]):
        kept = fedscf.read_summary(summary_path, implicates=keep)
        assert sorted(kept["implicate"].unique()) == keep
        assert kept["wgt"].sum() == pytest.approx(total, rel=1e-12)


def test_one_implicate_carries_its_x42001(full_path, families):
    first = fedscf.read_full(full_path, ["x42001"], implicates=1)
    np.testing.assert_allclose(first["wgt"], first["x42001"], rtol=1e-15)


def test_select_implicates_validates_its_arguments(summary_path):
    frame = fedscf.read_summary(summary_path)
    assert fedscf.select_implicates(frame, None) is frame
    with pytest.raises(ValueError, match="empty"):
        fedscf.select_implicates(frame, [])
    with pytest.raises(ValueError, match="not in the data"):
        fedscf.select_implicates(frame, [0, 1])
    with pytest.raises(ValueError, match="not in the data"):
        fedscf.select_implicates(frame, 6)


@st.composite
def stacked_frames(draw, equal_totals: bool):
    """A stacked frame with 2-5 implicates and arbitrary positive weights."""
    n_families = draw(st.integers(1, 6))
    n_implicates = draw(st.integers(2, 5))
    weights = draw(
        st.lists(
            st.floats(0.01, 1e6, allow_nan=False),
            min_size=n_families * n_implicates,
            max_size=n_families * n_implicates,
        )
    )
    implicate = np.tile(np.arange(1, n_implicates + 1), n_families)
    wgt = np.array(weights)
    if equal_totals:
        for i in range(1, n_implicates + 1):
            wgt[implicate == i] /= wgt[implicate == i].sum()
    family = np.repeat(np.arange(1, n_families + 1), n_implicates)
    frame = pd.DataFrame(
        {"yy1": family, "y1": family * 10 + implicate, "implicate": implicate}
    )
    frame["wgt"] = wgt / n_implicates
    # As fedscf's readers do: the record says how many implicates to rescale
    # from, which a frame with fewer than five cannot say for itself.
    frame.attrs["fedscf"] = {"implicates": list(range(1, n_implicates + 1))}
    keep = draw(
        st.lists(
            st.integers(1, n_implicates), min_size=1, max_size=n_implicates, unique=True
        )
    )
    return frame, keep


@settings(max_examples=200, deadline=None)
@given(stacked_frames(equal_totals=True))
def test_weight_total_is_preserved_when_implicates_carry_equal_totals(drawn):
    frame, keep = drawn
    kept = fedscf.select_implicates(frame, keep)
    assert kept["wgt"].sum() == pytest.approx(frame["wgt"].sum(), rel=1e-9)


@settings(max_examples=200, deadline=None)
@given(stacked_frames(equal_totals=False))
def test_rescaled_total_is_the_mean_population_of_the_kept_implicates(drawn):
    """The exact identity, with no assumption about the weights."""
    frame, keep = drawn
    n = frame["implicate"].nunique()
    kept = fedscf.select_implicates(frame, keep)
    per_implicate = frame.groupby("implicate")["wgt"].sum() * n
    assert kept["wgt"].sum() == pytest.approx(per_implicate.loc[keep].mean(), rel=1e-9)
    assert len(kept) == frame["implicate"].isin(keep).sum()


@settings(max_examples=200, deadline=None)
@given(stacked_frames(equal_totals=False), st.data())
def test_selections_compose(drawn, data):
    """Selecting B from a selection of A is selecting B, for B within A."""
    frame, keep = drawn
    inner = data.draw(
        st.lists(st.sampled_from(keep), min_size=1, max_size=len(keep), unique=True)
    )
    twice = fedscf.select_implicates(fedscf.select_implicates(frame, keep), inner)
    once = fedscf.select_implicates(frame, inner)
    pd.testing.assert_frame_equal(twice, once, rtol=1e-12)


# --- replicate weights -------------------------------------------------------


def test_replicate_weights_are_weight_times_multiplicity(replicate_path, families):
    table = replicate_table(families)
    combined = fedscf.read_replicate_weights(replicate_path)
    assert combined.shape == (len(families) // N_IMPLICATES, N_REPLICATES)
    assert combined.index.name == "yy1" and combined.index.is_unique
    assert list(combined.columns[:2]) == ["rw1", "rw2"]
    weights = table[[f"wt1b{i}" for i in range(1, 1000)]].to_numpy()
    counts = table[[f"mm{i}" for i in range(1, 1000)]].to_numpy()
    drawn = ~np.isnan(counts)
    values = combined.to_numpy()
    np.testing.assert_array_equal(values[drawn], weights[drawn] * counts[drawn])
    assert (values[~drawn] == 0).all() and (values >= 0).all()
    assert not np.isnan(values).any()


def test_raw_replicate_weights_keep_missing_values(replicate_path, families):
    raw = fedscf.read_replicate_weights(replicate_path, raw=True)
    assert raw.shape == (len(families) // N_IMPLICATES, 2 * N_REPLICATES)
    assert raw["wt1b1"].isna().equals(raw["mm1"].isna())
    assert raw.isna().any().any()


def test_replicate_file_layout_variants(tmp_path, families):
    table = replicate_table(families)
    expected = fedscf.read_replicate_weights(write(tmp_path, table))
    upper = table.rename(columns=str.upper)
    old = upper.rename(columns={"Y1": "X1", "YY1": "XX1"})
    for variant in (upper, old, table[table.columns[::-1]]):
        pd.testing.assert_frame_equal(
            fedscf.read_replicate_weights(write(tmp_path, variant, "v.dta")), expected
        )


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda t: t.assign(y1=t["y1"] + 1), "first implicate"),
        (lambda t: t.drop(columns="mm999"), "replicate column"),
        (lambda t: t.drop(columns="yy1"), "yy1"),
    ],
)
def test_malformed_replicate_files_are_refused(tmp_path, families, damage, message):
    with pytest.raises(ValueError, match=message):
        fedscf.read_replicate_weights(
            write(tmp_path, damage(replicate_table(families)))
        )


# --- join --------------------------------------------------------------------


def test_join_is_one_to_one_and_keeps_summary_order(summary_path, full_path):
    summary = fedscf.read_summary(summary_path)
    full = fedscf.read_full(full_path, ["x5729", "x3014"])
    joined = fedscf.join(summary, full)
    assert list(joined.columns) == [*summary.columns, "x5729", "x3014"]
    pd.testing.assert_frame_equal(joined[summary.columns], summary)
    np.testing.assert_array_equal(joined["x5729"], full["x5729"])


@settings(max_examples=50, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_join_does_not_depend_on_row_order(seed):
    families = synthetic_families(n_families=6, seed=3)
    summary = fedscf.select_implicates(_frame(summary_table(families)), None)
    full = _frame(full_table(families).assign(wgt=families["x42001"] / 5))
    shuffled = full.sample(frac=1, random_state=seed % (2**32)).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        fedscf.join(summary, shuffled), fedscf.join(summary, full)
    )


def _frame(table: pd.DataFrame) -> pd.DataFrame:
    """A reader-shaped frame built in memory."""
    frame = table.copy()
    frame["yy1"] = frame["yy1"].astype("int64")
    frame["y1"] = frame["y1"].astype("int64")
    frame.insert(2, "implicate", frame["y1"] - frame["yy1"] * 10)
    return frame


def test_join_refuses_anything_but_a_bijection(summary_path, full_path):
    summary = fedscf.read_summary(summary_path)
    full = fedscf.read_full(full_path, ["x5729"])
    with pytest.raises(ValueError, match="one to one"):
        fedscf.join(summary, full.iloc[:-1])
    with pytest.raises(ValueError, match="one to one"):
        fedscf.join(summary.iloc[:-1], full)
    with pytest.raises(ValueError, match="one to one"):
        fedscf.join(
            fedscf.select_implicates(summary, [1, 2]),
            fedscf.select_implicates(full, [2, 3]),
        )
    with pytest.raises(ValueError, match="repeats"):
        fedscf.join(summary, pd.concat([full, full.iloc[[0]]]))
    with pytest.raises(ValueError, match="disagree"):
        fedscf.join(summary, full.assign(wgt=full["wgt"] * 1.01))
    with pytest.raises(ValueError, match="both frames"):
        fedscf.join(summary, full.assign(networth=0.0))
    with pytest.raises(ValueError, match="lacks"):
        fedscf.join(summary.drop(columns="wgt"), full)


def test_join_of_matching_implicate_subsets(summary_path, full_path):
    summary = fedscf.read_summary(summary_path, implicates=[1, 4])
    full = fedscf.read_full(full_path, ["x5729"], implicates=[1, 4])
    joined = fedscf.join(summary, full)
    assert len(joined) == len(summary) and sorted(joined["implicate"].unique()) == [
        1,
        4,
    ]


def test_known_fed_defect_warns_only_where_it_applies():
    from fedscf.read import _warn_known_issues

    frame = pd.DataFrame({"nhnfin": [1.0], "nfin": [1.0]})
    for wave, released, columns, expected in (
        (2022, "2026-10-09", ["nhnfin"], True),
        (1989, "2026-10-09", ["nhnfin", "nfin"], True),
        (2025, "2026-10-09", ["nhnfin"], False),
        (2022, "2026-11-18", ["nhnfin"], False),
        (1989, "2026-11-18", ["nhnfin"], False),
        (2022, "2024-04-03", ["nhnfin"], False),
        (2019, "2024-04-03", ["nhnfin"], True),
        (2019, "2023-10-18", ["nhnfin"], True),
        (2022, "2026-10-09", ["nfin"], False),
    ):
        item = fedscf.artifact(wave, "summary", released)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _warn_known_issues(item, frame[columns])
        warned = [w for w in caught if issubclass(w.category, fedscf.FedDataWarning)]
        assert bool(warned) == expected, (wave, released, columns)
    full = fedscf.artifact(2022, "full")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_known_issues(full, frame)


# --- review of 05ae5ee -------------------------------------------------------


def test_load_reads_every_wave_when_given_iterators(monkeypatch):
    calls = []

    def fake_load_summary(wave, columns, *, implicates, on_missing, cache_dir):
        columns = list(columns)
        implicates = None if implicates is None else list(implicates)
        calls.append((wave, columns, implicates))
        frame = pd.DataFrame(
            {"yy1": [1], "y1": [11], "implicate": [1], "wgt": [1.0]}
            | {name: [1.0] for name in columns}
        )
        frame.attrs["fedscf"] = {"wave": wave}
        return frame

    monkeypatch.setattr(fedscf.read, "load_summary", fake_load_summary)
    stacked = fedscf.load(iter([2022, 2025]), iter(["income"]), implicates=iter([1, 2]))
    assert calls == [(2022, ["income"], [1, 2]), (2025, ["income"], [1, 2])]
    assert stacked["income"].notna().all()


def test_the_full_file_weight_can_be_asked_for_by_name(full_path):
    named = fedscf.read_full(full_path, ["wgt", "x5729"])
    pd.testing.assert_frame_equal(named, fedscf.read_full(full_path, ["x5729"]))


def test_readers_record_the_implicates_and_selection_updates_them(summary_path):
    frame = fedscf.read_summary(summary_path)
    assert frame.attrs["fedscf"]["implicates"] == [1, 2, 3, 4, 5]
    two = fedscf.select_implicates(frame, [2, 4])
    assert two.attrs["fedscf"]["implicates"] == [2, 4]
    assert frame.attrs["fedscf"]["implicates"] == [1, 2, 3, 4, 5]
    assert fedscf.read_summary(summary_path, implicates=3).attrs["fedscf"] == {
        "implicates": [3]
    }


def test_selection_after_a_row_filter_rescales_by_the_recorded_implicates(
    summary_path,
):
    frame = fedscf.read_summary(summary_path)
    # A filter that happens to remove every row of implicate 5.
    filtered = frame.loc[frame["implicate"] != 5]
    expected = fedscf.select_implicates(frame, [1, 2])
    pd.testing.assert_frame_equal(fedscf.select_implicates(filtered, [1, 2]), expected)
    # Implicate 5 is still one of the data's implicates, with no rows.
    assert fedscf.select_implicates(filtered, [5]).empty


def test_an_unverified_load_asserts_nothing_about_the_pinned_file(
    monkeypatch, summary_path
):
    """Unchecked bytes may be a reissue: no release, dollars or hashes claimed."""
    monkeypatch.setattr(fedscf.read, "fetch_artifact", lambda item, **_: summary_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no FedDataWarning either
        frame = fedscf.load_summary(2022, allow_unverified=True)
    record = frame.attrs["fedscf"]
    assert record["verified"] is False
    assert record["released"] is None and record["dollar_year"] is None
    assert "sha256" not in record and "member_sha256" not in record
    assert record["url"] == fedscf.artifact(2022, "summary").locator
    assert record["implicates"] == [1, 2, 3, 4, 5]
    # A verified load of the same bytes checks the registry's row count.
    with pytest.raises(ValueError, match="rows"):
        fedscf.load_summary(2022)


# --- review of f8af338 -------------------------------------------------------


def test_join_of_loaded_frames_keeps_each_input_record(synthetic_waves):
    summary = fedscf.load(2025, "income")
    full = fedscf.read_full(fedscf.read.fetch_artifact(fedscf.artifact(2025, "full")))
    joined = fedscf.join(summary, full)
    records = joined.attrs["fedscf"]
    # One flat record per input, whatever shape each input's provenance had.
    assert isinstance(records, list) and all(isinstance(r, dict) for r in records)
    assert fedscf.read.recorded_waves(joined) == {2025}
    selected = fedscf.select_implicates(joined, [1, 2])
    assert fedscf.read.recorded_implicates(selected) == [1, 2]
    assert all(r["implicates"] == [1, 2] for r in selected.attrs["fedscf"])


def test_join_refuses_frames_from_two_waves(synthetic_waves):
    summary = fedscf.load_summary(2025, "income")
    with pytest.raises(ValueError, match="wave"):
        fedscf.join(summary, fedscf.load_full(2022, ["x5729"]))
    stacked = fedscf.load([2022, 2025], "income")
    joined = fedscf.join(
        stacked.loc[stacked["year"] == 2025].reset_index(drop=True),
        fedscf.load_full(2025, ["x5729"]),
    )
    assert fedscf.read.data_waves(joined) == {2025}


def test_load_refuses_a_wave_asked_for_twice(synthetic_waves):
    """The reviewer's case: load([2025, 2025]) doubled every total."""
    with pytest.raises(ValueError, match="more than once"):
        fedscf.load([2025, 2025], "income")
    with pytest.raises(ValueError, match="more than once"):
        fedscf.load([2022, 2025, 2022], "income")


def test_load_takes_year_as_a_column_it_adds(synthetic_waves):
    expected = fedscf.load(2025, "income")
    for columns in (["year", "income"], ["income", "year"], ("year", "income")):
        pd.testing.assert_frame_equal(fedscf.load(2025, columns), expected)
        pd.testing.assert_frame_equal(
            fedscf.load(2025, columns, on_missing="nan"), expected
        )
    assert list(fedscf.load(2025, "year").columns) == ["year", *STANDARD]


@pytest.mark.parametrize("name", ["yy1", "y1"])
@pytest.mark.parametrize("fraction", [0.1, 0.9])
def test_fractional_identifiers_are_refused(tmp_path, families, name, fraction):
    """Truncating 1.9 to 1 would join and count families that do not exist."""
    summary = summary_table(families).astype({name: "float64"})
    summary[name] += fraction
    with pytest.raises(ValueError, match="whole numbers"):
        fedscf.read_summary(write(tmp_path, summary))
    full = full_table(families).astype({name: "float64"})
    full[name] += fraction
    with pytest.raises(ValueError, match="whole numbers"):
        fedscf.read_full(write(tmp_path, full, "full.dta"))
    replicates = replicate_table(families).astype({name: "float64"})
    replicates[name] += fraction
    with pytest.raises(ValueError, match="whole numbers"):
        fedscf.read_replicate_weights(write(tmp_path, replicates, "rw.dta"))


@pytest.mark.parametrize("name", ["yy1", "y1"])
def test_identifiers_stored_as_text_are_refused(tmp_path, families, name):
    """The reviewer's case: "1.0000000000000001" would parse as the whole number 1."""
    summary = summary_table(families)
    summary[name] = summary[name].astype(str)
    summary.loc[0, name] = f"{summary.loc[0, name]}.0000000000000001"
    with pytest.raises(ValueError, match="not as numbers"):
        fedscf.read_summary(write(tmp_path, summary))
    replicates = replicate_table(families)
    replicates[name] = replicates[name].astype(str)
    with pytest.raises(ValueError, match="not as numbers"):
        fedscf.read_replicate_weights(write(tmp_path, replicates, "rw.dta"))


def test_whole_identifiers_stored_as_floats_are_read(tmp_path, families):
    table = summary_table(families).astype({"yy1": "float64", "y1": "float64"})
    as_floats = fedscf.read_summary(write(tmp_path, table))
    as_integers = fedscf.read_summary(write(tmp_path, summary_table(families), "i.dta"))
    pd.testing.assert_frame_equal(as_floats, as_integers)
    missing = table.astype({"yy1": "float64"})
    missing.loc[0, "yy1"] = np.nan
    with pytest.raises(ValueError, match="whole numbers"):
        fedscf.read_summary(write(tmp_path, missing, "m.dta"))

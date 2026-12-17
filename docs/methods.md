# Methods and invariants

## The Fed's files

The Fed publishes three Stata files for each wave, each a single `.dta` inside a zip:

| File | Zip | Rows | Contents |
| --- | --- | --- | --- |
| Summary extract | `scfpYYYYs.zip` | 5 per family | about 360 derived variables used in the Fed's report, including `wgt` |
| Full public data set | `scfYYYYs.zip` (`scfYYs.zip` through 2001) | 5 per family | about 5,000 survey variables `x1`... and their imputation flags `j1`... |
| Replicate weights | `scfYYYYrw1s.zip` (`scfYYrw1s.zip` through 1998) | 1 per family | `wt1b1`-`wt1b999` and `mm1`-`mm999` |

The registry records, for each file, the Fed's "Last updated" date and the SHA-256 of the zip and of the Stata member. Pins for the current full and replicate-weight files were computed from downloads on 2026-10-09, and for the current summary extracts on 2026-12-16. Earlier summary extracts were downloaded when they were current or recovered from the Internet Archive's captures of the same URLs; each was checked against its successor, value for value.

## Vintages of the summary extract

| Released | Dollars | Archive copies pinned |
| --- | --- | --- |
| 2023-10-18 | 2022 | 2019, 2022 |
| 2024-04-03 | 2022 | every wave from 1989 to 2022 |
| 2026-10-09 | 2025 | none: pinned, but the Internet Archive holds no copy |
| 2026-11-18 | 2025 | current |

The 2026 releases restate every earlier wave in 2025 dollars. Comparing the 2024-04-03 extract of each wave from 1989 to 2022 with the current (2026-11-18) one, variable by variable:

- 179 to 210 variables a wave are unchanged, among them the weight, the identifiers and the categorical variables. So are the payment-to-income ratios `pirtotal`, `pirmort`, `pircons` and `pirrev`, to within 4 parts in 10^16 (recomputed, so rounded differently, in 1989, 2007, 2013 and 2019);
- the other 135 to 152 are multiplied by 4789/4376, the ratio of the September CPI-U-RS for 2025 and 2022 in the Fed's `bulletin.macro.txt`, to within one part in a million, except that values of exactly -1 or -2 are left as they were. These occur in `houses`, `homeeq`, `nfin`, `kgbus`, `kgstmf` and `kgtotal`, in 4 to 43 rows a wave;
- `nhnfin` in waves before 2022 differs because the 2024 release had converted it twice (next section);
- five variables are new in 2026: `mpdebt`, `mpsave`, `mpspend`, `totspendnh` and `vacation`.

`tests/test_fed_data.py` (`pytest -m archive`) checks this for all 12 waves and pins the -1 and -2 values by wave and variable. The 2026-10-09 release, which the Internet Archive does not hold, differed from the current one only in `nhnfin`: compared with copies downloaded on 2026-10-09, the 2026-11-18 release changes `nhnfin` in every wave before 2025 and nothing else, and its 2025 extract holds the same values. The 2024-04-03 release had added `emergwork` to the 2019 and 2022 extracts and revised a few of their values.

## A defect in `nhnfin`, corrected on 2026-11-18

The Fed's macro defines `NHNFIN=NFIN-HOUSES`. In the 2023-10-18, 2024-04-03 and 2026-10-09 releases that held only for the release's newest wave. For every earlier wave a release restated in newer dollars, `nhnfin` was that difference times the wave's CPI factor, so the conversion had been applied twice: by 4789/1898 = 2.52 for 1989 in the 2026-10-09 files, 4789/4376 = 1.09 for 2022. Against the 2024-04-03 release, the 2026-10-09 release therefore multiplied `nhnfin` by (4789/4376)^2 = 1.198 rather than 4789/4376. The 2026-11-18 reissue corrects it: `nhnfin` equals `nfin - houses` in every wave, to within a dollar (one 2001 family with `houses` of -1, which the restatement left as it was, differs by $0.83). `load_summary` issues a `fedscf.FedDataWarning` when it returns `nhnfin` from an affected earlier release, and `tests/test_fed_data.py` checks the current release for every wave and the defect in the archived 2024 release.

## Standard errors

For a statistic $\theta$ estimated on implicates $m = 1, \dots, M$ ($M = 5$):

$$\hat\theta = \frac{1}{M}\sum_m \hat\theta_m, \qquad
B = \frac{1}{M-1}\sum_m (\hat\theta_m - \hat\theta)^2, \qquad
U = \frac{1}{R-1}\sum_{r=1}^{R} (\hat\theta_{1,r} - \bar\theta_{1,\cdot})^2,$$

where $\hat\theta_{1,r}$ is the statistic on the first implicate with replicate weight $r$ ($R = 999$), and the variance is $U + (1 + 1/M) B$. Replicate weight $r$ for a family is $\max(0, \text{wt1b}_r) \cdot \max(0, \text{mm}_r)$, with missing values counted as zero. This is the codebook's `MEANIT` macro. `fedscf.pool` applies the same combination to estimates and variances from any source, as the codebook's `MISECOMP` macro does.

`MEANIT` normalises a mean, and the cumulative weight share that locates a median, in one of two ways:

- called with `WHERE=`, it divides each implicate by its own weight total and each replicate by its own;
- called without it, it divides every implicate and every replicate by one population: the main weight's total over the five implicates, divided by five.

`fedscf.estimate` does the first for every statistic, with or without a row filter. `fedscf.meanit` implements both branches for the mean and the median. They differ through the weight totals, which match the population to within one part in a million for each implicate and 0.1 percent for each replicate: for median net worth in 2025 both give $215,916, with a standard error of $6,589.12 from `estimate` and $6,590.62 from `MEANIT` without `WHERE=`.

A row filter is how to estimate for a subpopulation, as with `MEANIT`'s `WHERE=`. Readers record the implicates a frame holds in `frame.attrs["fedscf"]`, which filters keep, so an implicate whose rows a filter removed still counts: its total is zero, and a mean or median over it raises. `estimate`'s `implicates=` names them for a frame without that record. `meanit`'s `where=` takes a boolean array, by position, or a boolean Series, by label, which must cover every row. Weights default to `wgt`, which sums to the population over all the frame's implicates together; for a weight such as `x42001` that sums to the population within each implicate, pass `weight_scale="implicate"`. Weights, main and replicate, must be finite and non-negative.

The provenance in `frame.attrs["fedscf"]` also names each source file's wave, and `join` keeps one record per input. `estimate` and `meanit` refuse rows of more than one wave, so a frame from `load([2022, 2025])` is filtered to one `year` first, and refuse replicate weights that record another wave than the data's: the Fed's waves share family identifiers, so another wave's replicate weights would otherwise match.

A quantile is the first value whose cumulative weight share reaches $q$, as in `MEANIT`. Shares are computed in floating point, so a share that is exactly $q$ in exact arithmetic, common with whole-number weights, can come out a rounding error either side of it, depending on how the weights were scaled: `select_implicates` multiplies `wgt` by $n/k$ and `estimate` multiplies it by $k$ again. `fedscf` counts a share within $10^{-12}$ of $q$ (`fedscf.SHARE_TOLERANCE`) as reaching it, so the quantile of identical implicates does not depend on which implicates are kept. `MEANIT` compares exactly; the two differ only at a tie lost to rounding. On the Fed's files no cumulative share of net worth or income, in any wave, implicate or replicate, lies within $4 \times 10^{-9}$ below one half, so the allowance changes none of their medians, and `tests/test_fed_data.py` checks that margin.

## Invariants

These hold for every input and are tested with Hypothesis (offline) or against the Fed's files (`pytest -m fed`):

- **Implicate decoding.** `implicate == y1 - yy1 * 10` lies in 1 to 5 for every row, whatever integer width the file stores the identifiers in.
- **Weight totals.** Keeping $k$ of $n$ implicates multiplies `wgt` by $n/k$; the total is then the mean population of the kept implicates, which equals the full total when implicates carry equal totals (the Fed's do, to one part in a million). Selections compose.
- **Identifiers.** `yy1` and `y1` are whole numbers, whatever type the file stores them in, or the reader raises: a fractional identifier is never truncated into another family's.
- **Join.** `join` returns a bijection on `(yy1, y1)` with matching weights, or raises; it also raises for frames that record different waves. Its result does not depend on row order, and its provenance is one record per input.
- **Verified fetch.** A path `fetch` returns holds a Stata file checked in that call against every hash its pin has: the zip against `sha256`, and the member against `member_sha256` or, without one, by extraction in that call from the checked zip. A cache directory is named by part of the zip's hash and is never taken as proof of the rest. A pin's directory receives only files that matched the pin, and nothing in it is deleted or overwritten before its replacement has matched, so any mismatch raises `HashMismatchError` and leaves the cache as it was. Vintages with one file name never share a cache path, nor do unverified fetches from different sources.
- **Routing.** A pin the registry knows, at the registry's URL, is fetched from where the registry says that vintage lives, however the `Artifact` was built (from a manifest entry, say): a superseded vintage from its archive, or with no archived copy from the cache alone, with no request, and otherwise `VintageUnavailableError`; `refresh` on it raises and deletes nothing. A zip hash of a registry vintage with any other member hash raises before any request.
- **Pooling.** With identical implicate estimates the pooled estimate is that value and the pooled variance equals the sampling variance, both exactly; otherwise the variance exceeds the sampling variance. The estimate is the mean of the implicate estimates and does not depend on their order.
- **Subpopulations.** For any row mask, `estimate` of a total over the masked rows equals `estimate` of the total of the variable times the mask over all rows, including when the mask removes whole implicates.
- **Waves.** `estimate` and `meanit` never pool rows of two waves, and never apply replicate weights recorded for another wave than the data's, including after `join` and after filtering a stacked `load` to one year.
- **Quantiles.** `weighted_quantile` returns one of the values, is non-decreasing in `q`, and with integer weights equals the quantile of the sample in which each row is repeated by its weight. For identical implicates with whole-number `x42001`, `estimate`'s quantile is the same whichever implicates `select_implicates` keeps.
- **Determinism.** The same inputs give the same frames and estimates.

Differential tests compare `estimate` with a line-by-line transcription of `MEANIT`'s `WHERE` branch, `meanit` with transcriptions of both branches, `pool` with `MISECOMP`, the replicate variance with microdf's, the quantile with NumPy's, and all 13 waves with the Fed's public-data tables.

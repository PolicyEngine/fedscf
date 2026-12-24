# Changelog

## 1.0.0 (unreleased)

The package is rebuilt and renamed from `scf` to `fedscf`, so that its import name cannot collide with the unrelated `scf` package on PyPI.

The repository moved from `PSLmodels/scf` to `PolicyEngine/fedscf`; GitHub redirects the old URLs.

### Added

- A registry of the Fed's Stata files for every wave from 1989 to 2025 (summary extract, full public data set, replicate weights), keyed by wave, file and Fed release date, with the SHA-256 of each zip and Stata member, row counts and sizes. It also pins 27 superseded summary extracts, 14 of them downloadable from the Internet Archive. Entries use the field names of Microcosm's source-stage manifest.
- A fetch that checks both the zip's and the Stata member's hash on every download and every cache hit, accepts caller-supplied hashes, and raises `HashMismatchError` on a mismatch. Downloads are staged and moved into the cache only once they match, so a failed download or refresh leaves the cache as it was. A release date or pin the registry knows is routed as the registry routes it, also for an `Artifact` rebuilt from a manifest entry and for an unverified fetch. Hashes that cannot be the file asked for (another wave's or kind's, another vintage's under a release date, or a zip and member of different files) raise before any request, in `fetch_artifact` as in `resolve`, and before an unverified fetch drops them.
- Readers for the summary extract, the full public data set and the replicate weights that give every wave one layout, decode implicates without the 16-bit overflow, refuse fractional or text identifiers, rescale weights when implicates are dropped, and join summary and full files one to one, keeping each input's provenance and refusing frames of two waves.
- `estimate` and `pool`: the Fed's standard errors from replicate weights and multiple imputation. `estimate` counts an implicate a row filter emptied, through the implicates readers record in `frame.attrs["fedscf"]` or its `implicates=` argument, takes per-implicate weights such as `x42001` with `weight_scale="implicate"`, and refuses rows of two waves or another wave's replicate weights, reading the wave from `year` when a pandas merge has dropped `attrs`. It refuses replicate weights not indexed by family, replicate weights that record they were read from the Fed's file (a pandas merge drops that record) without `rw1` to `rw999` once each, or with other columns, and a frame that records no implicates and holds fewer than five unless `implicates=` names them. Quantiles compare cumulative shares with `q` exactly, as `MEANIT` does, summing rows of equal value in order of weight so that the result does not depend on row order.
- `meanit`: the codebook's `MEANIT` macro for a mean and median, with and without its `WHERE=` branch. With `where=` it locates a median as `estimate` does, and refuses rows of an implicate outside the five. Its `where=` must be boolean and cover every row, and a Series is matched by label only when the labels are unique; missing values, nullable ones included, are left out.
- `FedDataWarning` for the Fed's `nhnfin`, which the releases from 2023-10-18 to 2026-10-09 converted to newer dollars twice; the 2026-11-18 reissue corrects it.
- `VintageUnavailableError` for a superseded vintage that is neither cached nor archived, or that `refresh=True` asks to download again.
- A `fedscf` command line: `list`, `fetch`, `verify`, `pin`. `pin` prints an entry in the layout of `registry.json`, with `--dollar-year` for a summary extract, and refuses a member name `fetch` would refuse.
- Tests against the Fed's files and published tables (`pytest -m fed`).

### Changed

- Python 3.11 or later is required; CI tests 3.11 to 3.15.
- `fedscf.load(years, columns)` replaces `scf.load`. It returns `year`, `yy1`, `y1`, `implicate` and `wgt` with every call, takes `year` in `columns`, refuses a wave asked for twice, and covers 2022 and 2025.

### Removed

- The microdf dependency, and `as_microdataframe`.

# Changelog

## 1.0.0 (unreleased)

The package is rebuilt and renamed from `scf` to `fedscf`, so that its import name cannot collide with the unrelated `scf` package on PyPI.

The repository moved from `PSLmodels/scf` to `PolicyEngine/fedscf`; GitHub redirects the old URLs.

### Added

- A registry of the Fed's Stata files for every wave from 1989 to 2025 (summary extract, full public data set, replicate weights), keyed by wave, file and Fed release date, with the SHA-256 of each zip and Stata member, row counts and sizes. It also pins 27 superseded summary extracts, 14 of them downloadable from the Internet Archive. Entries use the field names of Microcosm's source-stage manifest.
- A fetch that checks the Stata member's hash on every download and cache hit and the zip's on every download, accepts caller-supplied hashes, and raises `HashMismatchError` on a mismatch. Downloads are staged and moved into the cache only once they match, so a failed download or refresh leaves the cache as it was.
- Readers for the summary extract, the full public data set and the replicate weights that give every wave one layout, decode implicates without the 16-bit overflow, rescale weights when implicates are dropped, and join summary and full files one to one.
- `estimate` and `pool`: the Fed's standard errors from replicate weights and multiple imputation. `estimate` counts an implicate a row filter emptied, through the implicates readers record in `frame.attrs["fedscf"]` or its `implicates=` argument, and takes per-implicate weights such as `x42001` with `weight_scale="implicate"`.
- `meanit`: the codebook's `MEANIT` macro for a mean and median, with and without its `WHERE=` branch.
- `FedDataWarning` for the Fed's `nhnfin`, which the releases from 2023-10-18 to 2026-10-09 converted to newer dollars twice; the 2026-11-18 reissue corrects it.
- `VintageUnavailableError` for a superseded vintage that is neither cached nor archived, or that `refresh=True` asks to download again.
- A `fedscf` command line: `list`, `fetch`, `verify`, `pin`.
- Tests against the Fed's files and published tables (`pytest -m fed`).

### Changed

- `fedscf.load(years, columns)` replaces `scf.load`. It returns `year`, `yy1`, `y1`, `implicate` and `wgt` with every call and covers 2022 and 2025.

### Removed

- The microdf dependency, and `as_microdataframe`.

"""Verified fetch and cache, against a local server standing in for the Fed's.

Invariants:

* a path :func:`fedscf.fetch_artifact` returns holds bytes with the expected
  SHA-256, whether they were downloaded or found in the cache, and with a zip
  pin the cached zip matched all of it, not just the digits naming the
  directory;
* a hash mismatch always raises :class:`fedscf.HashMismatchError` and leaves
  the cache as it was: a pin's directory only ever receives files that matched
  it, and a refresh replaces a cached copy only once the new one has matched;
* a superseded vintage with no archived copy is served from the cache alone,
  with no request, and nothing of it is ever deleted;
* a registry pin at the registry's URL, or with no pin a registry release
  date, is routed as the registry routes that vintage, however the artifact
  was built and whether or not it is verified; pins from two vintages, or a
  pin and a release date that disagree, raise before any request; a member
  pin of a registry vintage finds that vintage where the cache files it;
* a fetch with no hash to check raises unless the caller opts out, and
  unverified fetches from different sources never share a cache path.
"""

from __future__ import annotations

import dataclasses
import itertools
import sys
import tempfile
from pathlib import Path

import pooch
import pytest
import requests
from hypothesis import given, settings
from hypothesis import strategies as st

import fedscf
from conftest import FileServer, sha256, to_zip_bytes
from fedscf.fetch import USER_AGENT, sha256_of
from fedscf.registry import Artifact

_names = itertools.count()


def serve(server: FileServer, payload: bytes, member: str = "data.dta") -> Artifact:
    """Serve ``payload`` as a zipped Stata member; return its pinned artifact."""
    name = f"file{next(_names)}.zip"
    zipped = to_zip_bytes(member, payload)
    return Artifact(
        wave=2099,
        file="summary",
        released="2099-01-01",
        locator=server.put(name, zipped),
        member=member,
        sha256=sha256(zipped),
        member_sha256=sha256(payload),
    )


def cached_files(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.rglob("*") if path.is_file())


def test_fetch_returns_the_verified_member(file_server, tmp_path):
    item = serve(file_server, b"stata bytes")
    path = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    assert path.read_bytes() == b"stata bytes"
    assert path.name == "data.dta"
    assert path.parent.name == item.sha256[:16]


def test_fetch_names_itself_to_the_server(file_server, tmp_path):
    item = serve(file_server, b"x")
    fedscf.fetch_artifact(item, cache_dir=tmp_path)
    assert file_server.requests[-1][1] == USER_AGENT
    assert USER_AGENT.startswith("fedscf/")


def test_second_fetch_uses_the_cache(file_server, tmp_path):
    item = serve(file_server, b"cache me")
    first = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    file_server.remove(Path(item.locator).name)  # a download would now 404
    assert fedscf.fetch_artifact(item, cache_dir=tmp_path) == first


def test_cache_dir_defaults_to_the_environment_variable(
    file_server, tmp_path, monkeypatch
):
    monkeypatch.setenv(fedscf.CACHE_ENV_VAR, str(tmp_path / "from-env"))
    assert fedscf.cache_dir() == tmp_path / "from-env"
    path = fedscf.fetch_artifact(serve(file_server, b"x"))
    assert tmp_path / "from-env" in path.parents


def test_zip_hash_mismatch_raises_and_caches_nothing(file_server, tmp_path):
    item = dataclasses.replace(serve(file_server, b"payload"), sha256="0" * 64)
    with pytest.raises(fedscf.HashMismatchError, match="reissues"):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)
    assert cached_files(tmp_path) == []


def test_member_hash_mismatch_raises_and_caches_nothing(file_server, tmp_path):
    item = dataclasses.replace(serve(file_server, b"payload"), member_sha256="0" * 64)
    with pytest.raises(fedscf.HashMismatchError, match="member"):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)
    # The zip matched its own pin, but the pin as a whole did not: neither file
    # reaches the cache.
    assert cached_files(tmp_path) == []


def test_hash_mismatch_error_is_a_value_error():
    assert issubclass(fedscf.HashMismatchError, ValueError)


def test_tampered_cached_member_is_replaced(file_server, tmp_path):
    item = serve(file_server, b"genuine")
    path = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    path.write_bytes(b"tampered")
    requests = len(file_server.requests)
    assert fedscf.fetch_artifact(item, cache_dir=tmp_path).read_bytes() == b"genuine"
    # Extracted again from the cached zip, which still matches: no download.
    assert len(file_server.requests) == requests


def test_tampered_cached_zip_is_downloaded_again(file_server, tmp_path):
    item = serve(file_server, b"genuine")
    path = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    (path.parent / Path(item.locator).name).write_bytes(b"not the zip")
    path.unlink()
    assert fedscf.fetch_artifact(item, cache_dir=tmp_path).read_bytes() == b"genuine"


def test_unpinned_fetch_needs_an_explicit_opt_out(file_server, tmp_path):
    item = dataclasses.replace(
        serve(file_server, b"payload"), sha256=None, member_sha256=None
    )
    with pytest.raises(fedscf.UnverifiedError):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)
    path = fedscf.fetch_artifact(item, cache_dir=tmp_path, allow_unverified=True)
    assert path.read_bytes() == b"payload"
    assert path.parent.name.startswith("unverified-")


def test_allow_unverified_skips_a_wrong_pin(file_server, tmp_path):
    item = dataclasses.replace(serve(file_server, b"payload"), sha256="0" * 64)
    path = fedscf.fetch_artifact(item, cache_dir=tmp_path, allow_unverified=True)
    assert path.read_bytes() == b"payload"


def test_a_member_pin_alone_is_enough(file_server, tmp_path):
    item = dataclasses.replace(serve(file_server, b"payload"), sha256=None)
    path = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    assert path.parent.name == f"member-{item.member_sha256[:16]}"


def test_vintages_with_one_name_do_not_share_a_cache_path(file_server, tmp_path):
    old = serve(file_server, b"old vintage")
    old_path = fedscf.fetch_artifact(old, cache_dir=tmp_path)
    # The Fed reissues the file under the same name.
    name = Path(old.locator).name
    zipped = to_zip_bytes("data.dta", b"new vintage")
    file_server.put(name, zipped)
    new = dataclasses.replace(
        old, sha256=sha256(zipped), member_sha256=sha256(b"new vintage")
    )
    new_path = fedscf.fetch_artifact(new, cache_dir=tmp_path)
    assert new_path != old_path
    assert old_path.read_bytes() == b"old vintage"
    assert new_path.read_bytes() == b"new vintage"
    # The old pin still resolves from the cache, and fails on a fresh download.
    assert fedscf.fetch_artifact(old, cache_dir=tmp_path) == old_path
    with pytest.raises(fedscf.HashMismatchError):
        fedscf.fetch_artifact(old, cache_dir=tmp_path / "fresh")


def test_refresh_downloads_again(file_server, tmp_path):
    item = dataclasses.replace(
        serve(file_server, b"first"), sha256=None, member_sha256=None
    )
    options = dict(cache_dir=tmp_path, allow_unverified=True)
    assert fedscf.fetch_artifact(item, **options).read_bytes() == b"first"
    file_server.put(Path(item.locator).name, to_zip_bytes("data.dta", b"second"))
    assert fedscf.fetch_artifact(item, **options).read_bytes() == b"first"
    refreshed = fedscf.fetch_artifact(item, refresh=True, **options)
    assert refreshed.read_bytes() == b"second"


def test_superseded_vintage_is_fetched_from_its_archive(file_server, tmp_path):
    item = serve(file_server, b"archived vintage")
    moved = dataclasses.replace(
        item,
        locator=f"{file_server.url}/gone/{Path(item.locator).name}",
        archive=item.locator,
        superseded=True,
    )
    path = fedscf.fetch_artifact(moved, cache_dir=tmp_path)
    assert path.read_bytes() == b"archived vintage"


def test_missing_file_raises_an_http_error(file_server, tmp_path):
    item = dataclasses.replace(
        serve(file_server, b"x"), locator=f"{file_server.url}/absent.zip"
    )
    with pytest.raises(requests.HTTPError):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)


@pytest.mark.parametrize("member", ["../escape.dta", "nested/data.dta", "", ".."])
def test_unsafe_member_names_are_refused(file_server, tmp_path, member):
    item = dataclasses.replace(serve(file_server, b"x"), member=member)
    with pytest.raises(ValueError, match="unsafe"):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)


def test_a_zip_without_the_member_is_refused(file_server, tmp_path):
    item = dataclasses.replace(serve(file_server, b"x"), member="other.dta")
    with pytest.raises(ValueError, match="no member"):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)


def test_only_stata_in_zip_is_supported(file_server, tmp_path):
    item = dataclasses.replace(serve(file_server, b"x"), format="csv")
    with pytest.raises(ValueError, match="format"):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)


def flip_one_character(digest: str, position: int) -> str:
    replacement = "0" if digest[position] != "0" else "1"
    return digest[:position] + replacement + digest[position + 1 :]


wrong_hashes = st.one_of(
    st.text(alphabet="0123456789abcdef", min_size=64, max_size=64),
    st.integers(0, 63),  # a near miss: the right hash with one character changed
)


def wrong(strategy_value: str | int, right: str) -> str | None:
    if isinstance(strategy_value, int):
        return flip_one_character(right, strategy_value)
    return None if strategy_value == right else strategy_value


@settings(max_examples=40, deadline=None)
@given(payload=st.binary(max_size=512), guess=wrong_hashes)
def test_any_wrong_zip_hash_raises(file_server, payload, guess):
    """Whatever the server sends, a zip hash that is not its own is refused."""
    url = file_server.put(f"file{next(_names)}.zip", payload)  # need not be a zip
    expected = wrong(guess, sha256(payload))
    if expected is None:
        return
    item = Artifact(
        wave=2099, file="summary", locator=url, member="data.dta", sha256=expected
    )
    with tempfile.TemporaryDirectory() as cache:
        with pytest.raises(fedscf.HashMismatchError):
            fedscf.fetch_artifact(item, cache_dir=cache)
        assert cached_files(Path(cache)) == []


@settings(max_examples=40, deadline=None)
@given(payload=st.binary(max_size=512), guess=wrong_hashes)
def test_any_wrong_member_hash_raises(file_server, payload, guess):
    """A member hash that is not the member's own is refused, zip pin or not."""
    item = serve(file_server, payload)
    expected = wrong(guess, item.member_sha256)
    if expected is None:
        return
    for pinned_zip in (item.sha256, None):
        bad = dataclasses.replace(item, sha256=pinned_zip, member_sha256=expected)
        with tempfile.TemporaryDirectory() as cache:
            with pytest.raises(fedscf.HashMismatchError):
                fedscf.fetch_artifact(bad, cache_dir=cache)
            assert cached_files(Path(cache)) == []


@settings(max_examples=40, deadline=None)
@given(payload=st.binary(max_size=512))
def test_the_right_hashes_always_return_the_payload(file_server, payload):
    """The other half of the property: matching pins never raise."""
    item = serve(file_server, payload)
    with tempfile.TemporaryDirectory() as cache:
        path = fedscf.fetch_artifact(item, cache_dir=cache)
        assert sha256_of(path) == item.member_sha256 == sha256(payload)
        # Determinism: the cached path and bytes are the same on a second call.
        again = fedscf.fetch_artifact(item, cache_dir=cache)
        assert again == path and again.read_bytes() == payload


def test_resolve_without_hashes_is_the_registry_entry():
    assert fedscf.resolve(2022, "summary") == fedscf.artifact(2022, "summary")
    earlier = fedscf.resolve(2022, "summary", released="2023-10-18")
    assert earlier == fedscf.artifact(2022, "summary", "2023-10-18")


def test_resolve_finds_the_vintage_a_caller_hash_belongs_to():
    earlier = fedscf.artifact(2022, "summary", "2023-10-18")
    assert fedscf.resolve(2022, "summary", sha256=earlier.sha256) == earlier
    assert (
        fedscf.resolve(2022, "summary", member_sha256=earlier.member_sha256) == earlier
    )
    assert fedscf.resolve(2022, "summary", sha256=earlier.sha256.upper()) == earlier


def test_resolve_trusts_only_the_caller_for_a_hash_it_does_not_know():
    chosen = fedscf.resolve(2022, "summary", sha256="a" * 64)
    current = fedscf.artifact(2022, "summary")
    assert chosen.sha256 == "a" * 64
    assert (chosen.locator, chosen.member) == (current.locator, current.member)
    # Nothing about the registry's file is asserted of the caller's.
    assert chosen.released is None and chosen.member_sha256 is None
    assert chosen.expected_rows is None and chosen.dollar_year is None
    member_only = fedscf.resolve(2022, "summary", member_sha256="b" * 64)
    assert member_only.sha256 is None and member_only.member_sha256 == "b" * 64


def test_resolve_refuses_a_release_date_that_contradicts_the_hash():
    with pytest.raises(KeyError):
        fedscf.resolve(2022, "summary", released="2023-10-18", sha256="a" * 64)


def test_resolve_selects_a_registry_file_only_when_every_hash_matches_it():
    """The reviewer's case: a known member with an unknown zip hash."""
    october = fedscf.artifact(2022, "summary", "2026-10-09")
    mixed = {"member_sha256": october.member_sha256, "sha256": "c" * 64}
    chosen = fedscf.resolve(2022, "summary", **mixed)
    assert (chosen.released, chosen.sha256) == (None, "c" * 64)
    assert chosen.locator == fedscf.artifact(2022, "summary").locator
    with pytest.raises(KeyError, match="not pinned to the hashes given"):
        fedscf.resolve(2022, "summary", released=october.released, **mixed)


def test_an_unarchived_superseded_vintage_is_served_only_from_the_cache(
    file_server, tmp_path
):
    item = serve(file_server, b"old vintage")
    cached = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    gone = dataclasses.replace(item, superseded=True, archive=None)
    requests_before = len(file_server.requests)
    # Cached: the verified member comes back with no download.
    assert fedscf.fetch_artifact(gone, cache_dir=tmp_path) == cached
    # Only the zip cached: extracted again, still no download.
    cached.unlink()
    assert fedscf.fetch_artifact(gone, cache_dir=tmp_path).read_bytes() == (
        b"old vintage"
    )
    assert len(file_server.requests) == requests_before
    # Nothing cached: a clear error, not a download that cannot match.
    with pytest.raises(fedscf.VintageUnavailableError, match="no archived copy"):
        fedscf.fetch_artifact(gone, cache_dir=tmp_path / "empty")
    assert len(file_server.requests) == requests_before


def test_registry_vintage_without_an_archive_raises_before_downloading(tmp_path):
    with pytest.raises(fedscf.VintageUnavailableError):
        fedscf.fetch(2022, "summary", released="2026-10-09", cache_dir=tmp_path)


# --- review of 05ae5ee: the cache changes only after verification ------------


def unarchived(item: Artifact) -> Artifact:
    """The same pin, now superseded with no archived copy anywhere."""
    return dataclasses.replace(item, superseded=True, archive=None)


def test_refresh_of_an_unarchived_vintage_keeps_the_only_copy(file_server, tmp_path):
    item = serve(file_server, b"only copy")
    cached = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    before = cached_files(tmp_path)
    requests_before = len(file_server.requests)
    with pytest.raises(fedscf.VintageUnavailableError, match="kept"):
        fedscf.fetch_artifact(unarchived(item), cache_dir=tmp_path, refresh=True)
    assert cached_files(tmp_path) == before
    assert len(file_server.requests) == requests_before
    assert fedscf.fetch_artifact(unarchived(item), cache_dir=tmp_path) == cached


def test_unarchived_vintage_with_a_corrupt_cache_makes_no_request(
    file_server, tmp_path
):
    item = serve(file_server, b"old vintage")
    member = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    zip_path = member.parent / Path(item.locator).name
    requests_before = len(file_server.requests)
    # A corrupt member is re-extracted from the verified zip, with no request.
    member.write_bytes(b"corrupt")
    path = fedscf.fetch_artifact(unarchived(item), cache_dir=tmp_path)
    assert path.read_bytes() == b"old vintage"
    # With the member gone and the zip corrupt, nothing can satisfy the pin.
    member.unlink()
    zip_path.write_bytes(b"not the zip")
    with pytest.raises(fedscf.VintageUnavailableError):
        fedscf.fetch_artifact(unarchived(item), cache_dir=tmp_path)
    assert len(file_server.requests) == requests_before
    # Nothing was deleted: the corrupt zip is still there to inspect.
    assert zip_path.read_bytes() == b"not the zip"


def test_a_failed_refresh_leaves_the_cached_copy(file_server, tmp_path):
    item = serve(file_server, b"genuine")
    cached = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    # The server now sends something else: the refresh fails its hash check.
    file_server.put(Path(item.locator).name, to_zip_bytes("data.dta", b"other"))
    with pytest.raises(fedscf.HashMismatchError):
        fedscf.fetch_artifact(item, cache_dir=tmp_path, refresh=True)
    after = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert after == before
    assert fedscf.fetch_artifact(item, cache_dir=tmp_path) == cached


def test_a_member_only_mismatch_caches_nothing_and_a_corrected_file_loads(
    file_server, tmp_path
):
    name = f"file{next(_names)}.zip"
    url = file_server.put(name, to_zip_bytes("data.dta", b"wrong"))
    item = Artifact(
        wave=2099,
        file="summary",
        locator=url,
        member="data.dta",
        member_sha256=sha256(b"right"),
    )
    with pytest.raises(fedscf.HashMismatchError, match="member"):
        fedscf.fetch_artifact(item, cache_dir=tmp_path)
    assert cached_files(tmp_path) == []
    file_server.put(name, to_zip_bytes("data.dta", b"right"))
    assert fedscf.fetch_artifact(item, cache_dir=tmp_path).read_bytes() == b"right"


def test_unverified_fetches_of_different_sources_do_not_share_a_path(
    file_server, tmp_path
):
    current = dataclasses.replace(
        serve(file_server, b"current"), sha256=None, member_sha256=None
    )
    archived_url = file_server.put(
        f"archived-{Path(current.locator).name}", to_zip_bytes("data.dta", b"old")
    )
    # The same file name, from an archive and with another release date.
    older = dataclasses.replace(
        current,
        released="2098-01-01",
        superseded=True,
        archive=archived_url,
    )
    options = dict(cache_dir=tmp_path, allow_unverified=True)
    old_path = fedscf.fetch_artifact(older, **options)
    new_path = fedscf.fetch_artifact(current, **options)
    assert old_path != new_path
    assert old_path.read_bytes() == b"old"
    assert new_path.read_bytes() == b"current"
    assert old_path.parent.name.startswith("unverified-")
    # Another release date alone, at the same URL, gets a path of its own.
    redated = dataclasses.replace(current, released="2097-01-01")
    assert fedscf.fetch_artifact(redated, **options) not in (old_path, new_path)


@pytest.mark.parametrize("digest", ["", "abc", "g" * 64, "a" * 63, "a" * 65])
@pytest.mark.parametrize("which", ["sha256", "member_sha256"])
def test_resolve_refuses_a_malformed_hash(digest, which):
    with pytest.raises(ValueError, match="64 hexadecimal"):
        fedscf.resolve(2022, "summary", **{which: digest})


def test_unsafe_member_names_are_refused_before_the_cache_is_touched(
    file_server, tmp_path
):
    item = serve(file_server, b"x")
    fedscf.fetch_artifact(item, cache_dir=tmp_path)
    before = cached_files(tmp_path)
    requests_before = len(file_server.requests)
    for refresh in (False, True):
        with pytest.raises(ValueError, match="unsafe"):
            fedscf.fetch_artifact(
                dataclasses.replace(item, member="../x.dta"),
                cache_dir=tmp_path,
                refresh=refresh,
            )
    assert cached_files(tmp_path) == before
    assert len(file_server.requests) == requests_before


# --- review of f8af338: a pin is checked in full, and routed by the registry --


@settings(max_examples=40)
@given(payload=st.binary(max_size=256), position=st.integers(0, 63))
def test_a_cached_member_is_never_returned_for_a_wrong_zip_pin(
    file_server, payload, position
):
    """The cache directory is named by part of the zip's hash; the rest counts.

    With the cache populated and the member's hash right, a zip hash wrong in
    any one digit still raises, and leaves the cache as it was.
    """
    item = serve(file_server, payload)
    bad = dataclasses.replace(item, sha256=flip_one_character(item.sha256, position))
    with tempfile.TemporaryDirectory() as cache:
        fedscf.fetch_artifact(item, cache_dir=cache)
        before = {p: p.read_bytes() for p in Path(cache).rglob("*") if p.is_file()}
        with pytest.raises(fedscf.HashMismatchError):
            fedscf.fetch_artifact(bad, cache_dir=cache)
        requests_before = len(file_server.requests)
        # An unarchived vintage is served from the cache alone, so the cached
        # copy is all there is, and it does not match the zip pin.
        with pytest.raises(fedscf.VintageUnavailableError):
            fedscf.fetch_artifact(unarchived(bad), cache_dir=cache)
        assert len(file_server.requests) == requests_before
        after = {p: p.read_bytes() for p in Path(cache).rglob("*") if p.is_file()}
        assert after == before


def test_a_zip_pin_needs_the_cached_zip(file_server, tmp_path):
    item = serve(file_server, b"payload")
    member = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    (member.parent / Path(item.locator).name).unlink()
    # The member alone cannot show which zip it came from, so it is fetched
    # again, or for an unarchived vintage refused.
    with pytest.raises(fedscf.VintageUnavailableError):
        fedscf.fetch_artifact(unarchived(item), cache_dir=tmp_path)
    assert fedscf.fetch_artifact(item, cache_dir=tmp_path).read_bytes() == b"payload"


class Intercepted(Exception):
    """Raised in place of a download, so a test can see where it would go."""


@pytest.fixture
def downloads(monkeypatch) -> list[str]:
    """URLs fetch tried to download; each attempt raises :class:`Intercepted`."""
    urls: list[str] = []

    def retrieve(url, **_):
        urls.append(url)
        raise Intercepted(url)

    monkeypatch.setattr(pooch, "retrieve", retrieve)
    return urls


def test_a_manifest_round_trip_keeps_a_vintage_off_the_feds_url(downloads, tmp_path):
    october = fedscf.artifact(2022, "summary", "2026-10-09")
    rebuilt = Artifact.from_manifest(october.manifest_entry())
    with pytest.raises(fedscf.VintageUnavailableError):
        fedscf.fetch_artifact(rebuilt, cache_dir=tmp_path)
    assert downloads == []
    april = fedscf.artifact(2022, "summary", "2024-04-03")
    with pytest.raises(Intercepted):
        fedscf.fetch_artifact(
            Artifact.from_manifest(april.manifest_entry()), cache_dir=tmp_path
        )
    assert downloads == [april.archive]


def test_a_microcosm_entry_is_routed_to_its_archive(downloads, tmp_path):
    april = fedscf.artifact(2022, "summary", "2024-04-03")
    # The shape of Microcosm's entry: no wave, file or release date.
    entry = {name: getattr(april, name) for name in fedscf.MANIFEST_FIELDS}
    rebuilt = Artifact.from_manifest(entry, wave=2022, file="summary")
    with pytest.raises(Intercepted):
        fedscf.fetch_artifact(rebuilt, cache_dir=tmp_path)
    assert downloads == [april.archive]


def test_registry_routing_needs_the_registry_url(downloads, tmp_path):
    april = fedscf.artifact(2022, "summary", "2024-04-03")
    mirror = dataclasses.replace(
        april, locator="https://mirror.example/scf2022s.zip", superseded=False
    )
    with pytest.raises(Intercepted):
        fedscf.fetch_artifact(mirror, cache_dir=tmp_path)
    # A caller's own copy of the bytes is fetched from where the caller says.
    assert downloads == ["https://mirror.example/scf2022s.zip"]


def test_resolve_refuses_pins_from_two_vintages(downloads, tmp_path):
    october = fedscf.artifact(2022, "summary", "2026-10-09")
    november = fedscf.artifact(2022, "summary")
    for zip_pin, member_pin in (
        (october.sha256, november.member_sha256),
        (november.sha256, october.member_sha256),
        (october.sha256, "c" * 64),
    ):
        with pytest.raises(ValueError, match="contradict"):
            fedscf.resolve(2022, "summary", sha256=zip_pin, member_sha256=member_pin)
        with pytest.raises(ValueError, match="contradict"):
            fedscf.fetch(
                2022,
                "summary",
                sha256=zip_pin,
                member_sha256=member_pin,
                cache_dir=tmp_path,
            )
    assert downloads == []
    # A zip the registry does not know may still hold a known member, as a
    # re-zipped reissue would: the caller's pins are checked as given.
    rezipped = fedscf.resolve(
        2022, "summary", sha256="a" * 64, member_sha256=november.member_sha256
    )
    assert rezipped.released is None and rezipped.sha256 == "a" * 64


# --- review of d64c668: fetch_artifact applies resolve's rules ---------------


def test_fetch_artifact_refuses_pins_from_two_vintages(downloads, tmp_path):
    """The reviewer's case: an October manifest entry with November's member."""
    october = fedscf.artifact(2022, "summary", "2026-10-09")
    entry = october.manifest_entry()
    entry["member_sha256"] = fedscf.artifact(2022, "summary").member_sha256
    with pytest.raises(ValueError, match="contradict"):
        fedscf.fetch_artifact(Artifact.from_manifest(entry), cache_dir=tmp_path)
    assert downloads == []


def test_fetch_artifact_refuses_hashes_of_another_release(downloads, tmp_path):
    november = fedscf.artifact(2022, "summary")
    mislabelled = dataclasses.replace(november, released="2026-10-09")
    with pytest.raises(
        ValueError, match="released 2026-10-09: they are the file released 2026-11-18"
    ):
        fedscf.fetch_artifact(mislabelled, cache_dir=tmp_path)
    assert downloads == []


def test_a_release_date_routes_an_unverified_fetch(downloads, tmp_path):
    """The reviewer's case: a hashless October entry reached the Fed's URL."""
    for released in ("2026-10-09", "2024-04-03"):
        entry = fedscf.artifact(2022, "summary", released).manifest_entry()
        del entry["sha256"], entry["member_sha256"]
        hashless = Artifact.from_manifest(entry)
        with pytest.raises(fedscf.UnverifiedError):
            fedscf.fetch_artifact(hashless, cache_dir=tmp_path)
        if released == "2026-10-09":
            with pytest.raises(fedscf.VintageUnavailableError):
                fedscf.fetch_artifact(
                    hashless, cache_dir=tmp_path, allow_unverified=True
                )
        else:
            with pytest.raises(Intercepted):
                fedscf.fetch_artifact(
                    hashless, cache_dir=tmp_path, allow_unverified=True
                )
    april = fedscf.artifact(2022, "summary", "2024-04-03")
    assert downloads == [april.archive]


def test_a_member_pin_finds_its_vintage_where_the_cache_files_it(
    file_server, tmp_path, monkeypatch
):
    """The reviewer's case: a member-only entry missed a cache-only vintage."""
    item = serve(file_server, b"october bytes")
    cached = fedscf.fetch_artifact(item, cache_dir=tmp_path)
    # The vintage is now superseded, and no archive holds it.
    registry = [dataclasses.replace(item, superseded=True, archive=None)]
    monkeypatch.setattr(
        sys.modules["fedscf.fetch"],
        "artifacts",
        lambda wave=None, file=None, **_: (
            registry if (wave, file) in ((2099, "summary"), (None, None)) else []
        ),
    )
    member_only = dataclasses.replace(item, sha256=None)
    requests_before = len(file_server.requests)
    assert fedscf.fetch_artifact(member_only, cache_dir=tmp_path) == cached
    assert len(file_server.requests) == requests_before
    # Both hashes are checked there: a corrupt zip is not taken for the pin.
    cached.unlink()
    (cached.parent / Path(item.locator).name).write_bytes(b"not the zip")
    with pytest.raises(fedscf.VintageUnavailableError):
        fedscf.fetch_artifact(member_only, cache_dir=tmp_path)
    assert len(file_server.requests) == requests_before


def test_a_release_date_cannot_carry_another_vintages_bytes(monkeypatch, tmp_path):
    """Round 4: an October date with November's member hash and an unknown
    zip hash reached the Fed's URL, and unverified, filed November's bytes
    where a later hashless October fetch returned them."""
    october = fedscf.artifact(2022, "summary", "2026-10-09")
    november = fedscf.artifact(2022, "summary")
    served = to_zip_bytes(october.member, b"what the Fed serves now")
    urls: list[str] = []

    def retrieve(url, known_hash, fname, path, **_):
        urls.append(url)
        target = Path(path) / fname
        target.write_bytes(served)
        return str(target)

    monkeypatch.setattr(pooch, "retrieve", retrieve)
    entry = october.manifest_entry()
    entry.update(sha256=sha256(served), member_sha256=november.member_sha256)
    poison = Artifact.from_manifest(entry)
    for unverified in (False, True):
        with pytest.raises(ValueError, match="they are the file released 2026-11-18"):
            fedscf.fetch_artifact(
                poison, cache_dir=tmp_path, allow_unverified=unverified
            )
    hashless = october.manifest_entry()
    del hashless["sha256"], hashless["member_sha256"]
    with pytest.raises(fedscf.VintageUnavailableError):
        fedscf.fetch_artifact(
            Artifact.from_manifest(hashless), cache_dir=tmp_path, allow_unverified=True
        )
    assert urls == []
    assert cached_files(tmp_path) == []


def test_a_rezipped_copy_keeps_its_release_date(downloads, tmp_path):
    """A zip hash the registry does not know, with the dated member, is a
    re-zipped copy of that vintage, routed as the vintage is."""
    october = fedscf.artifact(2022, "summary", "2026-10-09")
    rezipped = dataclasses.replace(october, sha256="0" * 64)
    with pytest.raises(fedscf.VintageUnavailableError):
        fedscf.fetch_artifact(rezipped, cache_dir=tmp_path)
    unknown_member = dataclasses.replace(
        october, sha256="1" * 64, member_sha256="0" * 64
    )
    with pytest.raises(ValueError, match="released 2026-10-09: its zip hashes to"):
        fedscf.fetch_artifact(unknown_member, cache_dir=tmp_path)
    assert downloads == []


@pytest.mark.parametrize("name", ["sha256", "member_sha256"])
def test_a_hash_of_another_wave_raises_before_any_request(downloads, tmp_path, name):
    other = fedscf.artifact(2019, "summary")
    with pytest.raises(ValueError, match="2019 'summary' file .*not of a 2022"):
        fedscf.fetch(2022, cache_dir=tmp_path, **{name: getattr(other, name)})
    with pytest.raises(ValueError, match="not of a 2022 'full' file"):
        fedscf.fetch(
            2022,
            "full",
            cache_dir=tmp_path,
            **{name: getattr(fedscf.artifact(2022, "summary"), name)},
        )
    assert downloads == []


def test_a_contradiction_raises_at_a_mirror_too(downloads, tmp_path):
    october = fedscf.artifact(2022, "summary", "2026-10-09")
    november = fedscf.artifact(2022, "summary")
    mirror = "https://mirror.example/scfp2022s.zip"
    poison = dataclasses.replace(
        october, locator=mirror, sha256="a" * 64, member_sha256=november.member_sha256
    )
    for unverified in (False, True):
        with pytest.raises(ValueError, match="they are the file released 2026-11-18"):
            fedscf.fetch_artifact(
                poison, cache_dir=tmp_path, allow_unverified=unverified
            )
    misdated = dataclasses.replace(november, locator=mirror, released="2025-01-01")
    with pytest.raises(ValueError, match="released 2026-11-18, not 2025-01-01"):
        fedscf.fetch_artifact(misdated, cache_dir=tmp_path)
    # A consistent pin at a mirror is fetched from the mirror.
    with pytest.raises(Intercepted, match="mirror.example"):
        fedscf.fetch_artifact(
            dataclasses.replace(november, locator=mirror), cache_dir=tmp_path
        )
    assert downloads == [mirror]

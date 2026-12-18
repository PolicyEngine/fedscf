"""Download a Fed SCF file, check it against its pinned hashes and cache it.

The cache holds one directory per pin, ``<cache>/<zip name>/<pin>``, where the
pin is the first 16 hex digits of the zip's SHA-256 (``member-`` and those of
the Stata member's when only the member is pinned). The directory name only
files the copy: it is never taken as proof of the full pin. A file is moved
into a pin's directory only after it has matched that pin, and nothing there
is deleted or overwritten before its replacement has matched. A cached
member that no longer matches is extracted again from a cached zip that does;
failing that, the file is downloaded again and replaces the cached copy once
it matches. A download that fails its check raises :class:`HashMismatchError`
and leaves the cache as it was.

Every path :func:`fetch` returns points at a Stata file checked in that call
against every hash the pin has: the cached zip against ``sha256``, and the
member against ``member_sha256`` or, without one, by extracting it in that
call from the checked zip. Hashes given to :func:`fetch` that all match one
registry file resolve to it, and both its hashes are checked; others are
checked as given, as :func:`resolve` describes. An
artifact pinned by its member alone is checked on the member alone, and for
a registry file is also looked for, with both hashes checked, where the
cache files that file.

A release date the registry knows, or without one a pin it knows, at the
registry's URL, is fetched from where the registry says that vintage now
lives, however the artifact was built: from its archive, or for a superseded
vintage no archive holds, from the cache alone with no network request.
Hashes that cannot be the file asked for (another wave's, another vintage's
under a release date, or a zip and member of different files) raise before
any request.

`pooch <https://www.fatiando.org/pooch/>`_ downloads into a staging
directory next to the cache and checks the zip's hash there.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import tempfile
import zipfile
from importlib import metadata
from pathlib import Path, PurePosixPath

import pooch

from fedscf.registry import Artifact, artifact, artifacts

__all__ = [
    "CACHE_ENV_VAR",
    "HashMismatchError",
    "UnverifiedError",
    "VintageUnavailableError",
    "cache_dir",
    "fetch",
    "fetch_artifact",
    "resolve",
    "sha256_of",
]

#: Environment variable that moves the cache.
CACHE_ENV_VAR = "FEDSCF_CACHE"

try:
    _VERSION = metadata.version("fedscf")
except metadata.PackageNotFoundError:  # running from a source tree
    _VERSION = "0"

#: The Fed's server answers 403 to urllib's default agent, so name the caller.
USER_AGENT = f"fedscf/{_VERSION} (+https://github.com/PolicyEngine/fedscf)"

_CHUNK_BYTES = 1 << 20


class HashMismatchError(ValueError):
    """A file's SHA-256 is not the expected one."""


class UnverifiedError(ValueError):
    """A fetch was asked for with no hash to check and without opting out."""


class VintageUnavailableError(LookupError):
    """A superseded vintage that is neither cached nor archived anywhere."""


def cache_dir() -> Path:
    """Where downloads are kept: ``$FEDSCF_CACHE`` or the OS cache directory."""
    override = os.environ.get(CACHE_ENV_VAR)
    return Path(override).expanduser() if override else Path(pooch.os_cache("fedscf"))


def sha256_of(path: str | os.PathLike[str]) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


_HEX = frozenset("0123456789abcdef")


def _digest(value: str | None, name: str) -> str | None:
    """A caller's hash in lower case, or ``None`` when not given."""
    if value is None:
        return None
    text = str(value).lower()
    if len(text) != 64 or not set(text) <= _HEX:
        raise ValueError(f"{name} must be 64 hexadecimal digits; got {value!r}")
    return text


def resolve(
    wave: int,
    file: str = "summary",
    *,
    released: str | None = None,
    sha256: str | None = None,
    member_sha256: str | None = None,
) -> Artifact:
    """Choose the artifact a fetch should check against.

    With no hashes this is the registry entry for ``(wave, file, released)``.
    Hashes the caller supplies take precedence over the registry's:

    * if they match a registry vintage, that vintage is used, so an earlier
      pin keeps resolving after the Fed reissues the file;
    * a zip hash of a registry vintage with any other member hash raises
      :class:`ValueError`: no file can match both;
    * otherwise the Fed's current URL is checked against the caller's hashes
      alone, which is how to pin a reissue this package does not know yet,
      or a re-zipped copy of a member the registry knows.
    """
    if sha256 is None and member_sha256 is None:
        return artifact(wave, file, released)
    wanted_zip = _digest(sha256, "sha256")
    wanted_member = _digest(member_sha256, "member_sha256")
    _check_consistent(wave, file, wanted_zip, wanted_member)
    matches = [
        item
        for item in artifacts(wave, file)
        if (wanted_zip is None or item.sha256 == wanted_zip)
        and (wanted_member is None or item.member_sha256 == wanted_member)
        and (released is None or item.released == released)
    ]
    if matches:
        current = [item for item in matches if not item.superseded]
        return (current or matches)[-1]
    if released is not None:
        raise KeyError(
            f"the {wave} {file!r} file released {released} is not pinned to "
            "the hashes given"
        )
    return dataclasses.replace(
        artifact(wave, file),
        released=None,
        sha256=wanted_zip,
        member_sha256=wanted_member,
        expected_rows=None,
        size_bytes=None,
        member_size_bytes=None,
        dollar_year=None,
        superseded=False,
        archive=None,
    )


def fetch(
    wave: int,
    file: str = "summary",
    *,
    released: str | None = None,
    sha256: str | None = None,
    member_sha256: str | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    allow_unverified: bool = False,
    refresh: bool = False,
) -> Path:
    """Return the path of a wave's verified Stata file, downloading if needed.

    Args:
        wave: Survey year.
        file: ``"summary"``, ``"full"`` or ``"replicate_weights"``.
        released: Fed release date of the vintage wanted; the current one by
            default.
        sha256: Expected SHA-256 of the zip, in place of the registry's.
        member_sha256: Expected SHA-256 of the Stata file inside the zip.
        cache_dir: Cache directory; see :func:`cache_dir` for the default.
        allow_unverified: Skip hash checks. The file is whatever the source
            served when it was first fetched into this cache, which for a
            current vintage is the Fed's file at that moment and may be a
            later reissue than the registry knows. Each source URL and
            release date has its own cache entry.
        refresh: Download again even if a cached copy exists. The cached
            copy is replaced only once the new download has matched.

    Raises:
        HashMismatchError: If the zip or the Stata file does not match.
        VintageUnavailableError: For a superseded vintage that no archive
            holds, when it is not cached or ``refresh`` is asked for.
    """
    chosen = resolve(
        wave, file, released=released, sha256=sha256, member_sha256=member_sha256
    )
    return fetch_artifact(
        chosen, cache_dir=cache_dir, allow_unverified=allow_unverified, refresh=refresh
    )


def fetch_artifact(
    item: Artifact,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    allow_unverified: bool = False,
    refresh: bool = False,
    timeout: float = 120.0,
) -> Path:
    """Fetch and verify one :class:`~fedscf.registry.Artifact`; see :func:`fetch`.

    An artifact at a registry URL whose release date is a registry
    vintage's, or which has no such date but a pin naming a registry
    vintage, is routed as the registry routes that vintage. So one rebuilt
    from a manifest entry, which does not record where a superseded vintage
    now lives, is still fetched from its archive, or from the cache alone,
    with or without ``allow_unverified``. Hashes or a release date that
    contradict the registry raise :class:`ValueError` before any request.
    """
    if item.format != "stata_in_zip":
        raise ValueError(f"cannot fetch format {item.format!r}")
    _check_member_name(item.member)
    item, known = _routed(item)
    pinned = item.sha256 is not None or item.member_sha256 is not None
    if allow_unverified:
        item = dataclasses.replace(item, sha256=None, member_sha256=None)
    elif not pinned:
        raise UnverifiedError(
            f"no hash to check the {item.wave} {item.file!r} file against; pass "
            "sha256= or member_sha256=, or allow_unverified=True"
        )
    places = [(item, _directory(item, cache_dir))]
    if (
        known is not None
        and item.sha256 is None
        and item.member_sha256 is not None
        and known.sha256 is not None
    ):
        # A member pin of a registry vintage: fetch files that vintage under
        # its zip hash, where both hashes are checked.
        filed = dataclasses.replace(item, sha256=known.sha256)
        places.append((filed, _directory(filed, cache_dir)))
    if item.superseded and item.archive is None:
        # The Fed's URL now serves a later vintage and no archive holds this
        # one: only the cache can satisfy the pin, and nothing in it may go.
        return _from_cache_only(places, refresh)
    if not refresh:
        for candidate, directory in places:
            cached = _cached(candidate, directory)
            if cached is not None:
                return cached
    return _download(item, places[0][1], timeout)


def _check_consistent(
    wave: int, file: str, sha256: str | None, member_sha256: str | None
) -> None:
    """Raise if the hashes given name a registry file they cannot be.

    A hash the registry knows names one wave's file, so it cannot be another
    wave's or kind's; and a zip hash names one member, so a different member
    hash cannot be satisfied by anything.
    """
    for known in artifacts():
        for name, given, theirs in (
            ("sha256", sha256, known.sha256),
            ("member_sha256", member_sha256, known.member_sha256),
        ):
            if (
                given is not None
                and given == theirs
                and ((known.wave, known.file) != (wave, file))
            ):
                raise ValueError(
                    f"{name} is that of the {known.wave} {known.file!r} file "
                    f"released {known.released}, not of a {wave} {file!r} file"
                )
    if sha256 is None or member_sha256 is None:
        return
    for known in artifacts(wave, file):
        if known.sha256 == sha256 and known.member_sha256 != member_sha256:
            raise ValueError(
                f"the hashes given contradict each other: sha256 is the {wave} "
                f"{file!r} zip released {known.released}, whose member hashes to "
                f"{known.member_sha256}, not {member_sha256}"
            )


def _routed(item: Artifact) -> tuple[Artifact, Artifact | None]:
    """``item`` with the registry's routing, and the registry vintage it names.

    The vintage is named by its release date, or, with no date the registry
    knows, by the pin, every hash of which must be the vintage's; it is
    routed only at the registry's URL (a caller's mirror of the same bytes is
    fetched from the mirror). Under a registry date, a member hash must be
    that vintage's, and a zip hash either that vintage's or one the registry
    does not know (a re-zipped copy); anything else raises, as do hashes of a
    registry vintage given with a date it does not have, at any URL. Checked
    before ``allow_unverified`` drops the hashes, so a contradiction never
    reaches the network or the cache.
    """
    _check_consistent(item.wave, item.file, item.sha256, item.member_sha256)
    every = artifacts(item.wave, item.file)
    dated = [
        known
        for known in every
        if item.released is not None and known.released == item.released
    ]
    if dated:
        known = dated[-1]
        zip_known = any(other.sha256 == item.sha256 for other in every)
        if item.member_sha256 not in (None, known.member_sha256) or (
            item.sha256 not in (None, known.sha256) and zip_known
        ):
            # Which vintage the hashes name, a zip hash the registry does
            # not know aside.
            others = [
                other.released
                for other in every
                if item.member_sha256 in (None, other.member_sha256)
                and (item.sha256 in (None, other.sha256) or not zip_known)
            ]
            whose = (
                f"they are the file released {others[-1]}"
                if others
                else f"its zip hashes to {known.sha256} and its member to "
                f"{known.member_sha256}"
            )
            raise ValueError(
                f"the hashes given are not those of the {item.wave} "
                f"{item.file!r} file released {item.released}: {whose}"
            )
        named = dated
    elif item.sha256 is None and item.member_sha256 is None:
        named = []
    else:
        named = [
            known
            for known in every
            if item.sha256 in (None, known.sha256)
            and item.member_sha256 in (None, known.member_sha256)
        ]
        if item.released is not None and named:
            raise ValueError(
                f"the hashes given are the {item.wave} {item.file!r} file "
                f"released {named[-1].released}, not {item.released}"
            )
    # Contradictions raise wherever the file comes from; routing applies only
    # at the registry's URL.
    named = [known for known in named if known.locator == item.locator]
    if not named:
        return item, None
    current = [known for known in named if not known.superseded]
    known = (current or named)[-1]
    routed = dataclasses.replace(
        item, superseded=known.superseded, archive=known.archive
    )
    return routed, known


def _check_member_name(name: str) -> None:
    if PurePosixPath(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"unsafe member name {name!r}")


def _zip_name(item: Artifact) -> str:
    return PurePosixPath(item.locator).name


def _cached(item: Artifact, directory: Path) -> Path | None:
    """The cached member if every hash of the pin checks in this call, else ``None``.

    The directory is named by only part of the zip's hash, so with a zip pin
    the cached zip is checked against all of it before the member is used.
    Reads and adds files but never deletes one.
    """
    member = directory / item.member
    archive = directory / _zip_name(item)
    if item.sha256 is not None and (
        not archive.is_file() or sha256_of(archive) != item.sha256
    ):
        return None
    if item.member_sha256 is not None:
        if member.is_file() and sha256_of(member) == item.member_sha256:
            return member
    elif item.sha256 is None and member.is_file():
        return member  # unverified: whatever was stored here
    if not archive.is_file():
        return None
    try:
        return _extract(archive, item, directory)
    except (HashMismatchError, zipfile.BadZipFile):
        return None


def _from_cache_only(places: list[tuple[Artifact, Path]], refresh: bool) -> Path:
    item, directory = places[0]
    what = f"the {item.wave} {item.file} file released {item.released}"
    if refresh:
        raise VintageUnavailableError(
            f"cannot download {what} again: the Fed no longer serves it and no "
            "archive holds it. Any cached copy is kept; load it without "
            "refresh=True."
        )
    for candidate, place in places:
        cached = _cached(candidate, place)
        if cached is not None:
            return cached
    raise VintageUnavailableError(
        f"{what} is no longer served by the Fed and has no archived copy, "
        f"and no copy in {directory} matches its pin; load the current "
        "vintage instead"
    )


def _download(item: Artifact, directory: Path, timeout: float) -> Path:
    """Download into a staging directory; move into the cache once verified."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=directory.parent))
    try:
        try:
            downloaded = Path(
                pooch.retrieve(
                    url=item.url,
                    known_hash=f"sha256:{item.sha256}" if item.sha256 else None,
                    fname=_zip_name(item),
                    path=staging,
                    downloader=pooch.HTTPDownloader(
                        headers={"User-Agent": USER_AGENT}, timeout=timeout
                    ),
                )
            )
        except ValueError as error:
            if "does not match the known hash" not in str(error):
                raise
            raise HashMismatchError(f"{_describe(item)}: {error}{_HINT}") from error
        member = _extract(downloaded, item, staging)
        directory.mkdir(parents=True, exist_ok=True)
        os.replace(member, directory / item.member)
        os.replace(downloaded, directory / _zip_name(item))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return directory / item.member


_HINT = (
    " The Fed reissues SCF files under the same name. If this is a new release, "
    "pass its hash as sha256= once you have checked it, or upgrade fedscf."
)


def _describe(item: Artifact) -> str:
    return f"SCF {item.wave} {item.file} file ({item.url})"


def _directory(item: Artifact, root: str | os.PathLike[str] | None) -> Path:
    """One directory per pin, so vintages never share a cache path."""
    base = Path(root).expanduser() if root is not None else cache_dir()
    stem = _zip_name(item).removesuffix(".zip")
    if item.sha256:
        pin = item.sha256[:16]
    elif item.member_sha256:
        pin = f"member-{item.member_sha256[:16]}"
    else:
        # Nothing to check, so keep each source and release apart.
        source = f"{item.url}\n{item.released}".encode()
        pin = f"unverified-{hashlib.sha256(source).hexdigest()[:16]}"
    return base / stem / pin


def _extract(zip_path: Path, item: Artifact, directory: Path) -> Path:
    """Write the zip's Stata member to ``directory`` once its hash is confirmed.

    The member is written to a temporary file and moved into place only if it
    matches ``member_sha256``; a mismatch leaves ``directory`` as it was.
    """
    name = item.member
    _check_member_name(name)
    target = directory / name
    expected = item.member_sha256
    with zipfile.ZipFile(zip_path) as archive:
        if name not in archive.namelist():
            raise ValueError(
                f"{zip_path.name} has no member {name!r}; it holds {archive.namelist()}"
            )
        digest = hashlib.sha256()
        handle, temporary = tempfile.mkstemp(dir=directory, suffix=".part")
        try:
            with os.fdopen(handle, "wb") as out, archive.open(name) as member:
                for chunk in iter(lambda: member.read(_CHUNK_BYTES), b""):
                    digest.update(chunk)
                    out.write(chunk)
            actual = digest.hexdigest()
            if expected is not None and actual != expected:
                raise HashMismatchError(
                    f"{_describe(item)}: SHA256 hash of member {name!r} does not "
                    f"match the known hash: expected {expected} but got {actual}."
                    f"{_HINT}"
                )
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return target
